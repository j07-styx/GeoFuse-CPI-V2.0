#!/usr/bin/env python3
"""Create label-blind V3 feature arrays from pair_id/SMILES/sequence/endpoint CSV."""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import esm
import transformers
from rdkit import Chem,rdBase
from rdkit.Chem import rdFingerprintGenerator as rdgen
from transformers import AutoTokenizer,AutoModel

ROOT=Path(__file__).resolve().parent
ESM_PATH=Path.home()/".cache"/"torch"/"hub"/"checkpoints"/"esm2_t33_650M_UR50D.pt"
CHEMBERTA_DIR=Path.home()/".cache"/"huggingface"/"hub"/"models--DeepChem--ChemBERTa-77M-MLM"/"snapshots"/"ed8a5374f2024ec8da53760af91a33fb8f6a15ff"
WINDOW=1000;STRIDE=872;ESM_BATCH=2;CHEMBERTA_BATCH=64;MAX_TOKENS=512

def file_sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(8<<20),b""):h.update(block)
    return h.hexdigest()

def normalize_sequence(value):
    s="".join(str(value).split()).upper()
    if not 1<=len(s)<=6000:raise ValueError(f"Sequence length outside 1-6000: {len(s)}")
    s=s.translate(str.maketrans({"U":"X","B":"X","Z":"X","O":"X"}))
    if set(s)-set("ACDEFGHIKLMNPQRSTVWYX"):raise ValueError("Unsupported protein residue")
    return s

def sequence_sha(s):return hashlib.sha256(s.encode()).hexdigest()

def esm_embeddings(sequences,device):
    model,alphabet=esm.pretrained.load_model_and_alphabet_local(str(ESM_PATH))
    model.eval().to(device);converter=alphabet.get_batch_converter()
    lengths=np.asarray([len(s) for s in sequences],dtype=np.int32)
    counts=[np.zeros(n,dtype=np.int16) for n in lengths]
    sums=np.zeros((len(sequences),1280),dtype=np.float32);tasks=[]
    for sid,s in enumerate(sequences):
        for start in range(0,len(s),STRIDE):
            end=min(start+WINDOW,len(s));counts[sid][start:end]+=1
            tasks.append((sid,start,end,s[start:end]))
            if end==len(s):break
    for start in range(0,len(tasks),ESM_BATCH):
        batch=tasks[start:start+ESM_BATCH]
        data=[(f"{sid}_{lo}",chunk) for sid,lo,hi,chunk in batch]
        _,_,tokens=converter(data);tokens=tokens.to(device)
        with torch.inference_mode():
            if device.type=="cuda":
                with torch.autocast(device_type="cuda",dtype=torch.float16):out=model(tokens,repr_layers=[33],return_contacts=False)
            else:out=model(tokens,repr_layers=[33],return_contacts=False)
            reps=out["representations"][33].float()
        for j,(sid,lo,hi,chunk) in enumerate(batch):
            weight=torch.as_tensor(1.0/counts[sid][lo:hi],dtype=torch.float32,device=device)
            sums[sid]+=(reps[j,1:1+len(chunk),:]*weight[:,None]).sum(0).cpu().numpy()
        if (start//ESM_BATCH+1)%100==0 or start+len(batch)==len(tasks):
            print("ESM_WINDOWS",start+len(batch),len(tasks),flush=True)
    return (sums/lengths[:,None]).astype(np.float32)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",required=True,type=Path,help="CSV with pair_id, smiles_canonical, target_sequence, endpoint")
    ap.add_argument("--out",required=True,type=Path,help="Output NPZ feature archive")
    ap.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    ap.add_argument("--esm-checkpoint",type=Path,default=ESM_PATH)
    ap.add_argument("--chemberta-dir",type=Path,default=CHEMBERTA_DIR)
    args=ap.parse_args()
    if not args.input.is_file():ap.error(f"Input CSV not found: {args.input}")
    if not args.esm_checkpoint.is_file():raise FileNotFoundError(args.esm_checkpoint)
    if not args.chemberta_dir.is_dir():raise FileNotFoundError(args.chemberta_dir)
    if args.out.exists():raise FileExistsError(f"Refusing to overwrite: {args.out}")
    columns=["pair_id","smiles_canonical","target_sequence","endpoint"]
    frame=pd.read_csv(args.input,usecols=columns,dtype={"pair_id":str,"smiles_canonical":str,"target_sequence":str,"endpoint":str},low_memory=False)
    if frame.empty or frame[columns].isna().any().any():raise ValueError("Input has empty rows or missing required fields")
    if not frame.pair_id.is_unique:raise ValueError("pair_id must be unique per input row")
    if not frame.endpoint.isin(["Kd","Ki"]).all():raise ValueError("Only Kd/Ki endpoint rows are supported")
    # Canonicalize isomeric SMILES and fail rather than silently dropping stereochemistry.
    canonical=[]
    for i,smi in enumerate(frame.smiles_canonical.astype(str)):
        mol=Chem.MolFromSmiles(smi)
        if mol is None:raise ValueError(f"Invalid SMILES at row {i}, pair_id={frame.pair_id.iloc[i]}")
        canonical.append(Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True))
    frame["_smiles"]=canonical
    frame["_sequence"]=frame.target_sequence.map(normalize_sequence)
    smiles=sorted(frame._smiles.unique().tolist())
    sequences=sorted(frame._sequence.unique().tolist(),key=sequence_sha)
    smap={s:i for i,s in enumerate(smiles)};pmap={s:i for i,s in enumerate(sequences)}
    cidx=frame._smiles.map(smap).to_numpy(dtype=np.int64)
    pidx=frame._sequence.map(pmap).to_numpy(dtype=np.int64)
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(4)
    t0=time.time()
    print("INPUT_ROWS",len(frame),"UNIQUE_SMILES",len(smiles),"UNIQUE_SEQUENCES",len(sequences),"DEVICE",device,flush=True)
    generator=rdgen.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
    morgan=np.zeros((len(smiles),2048),dtype=np.uint8)
    for i,smi in enumerate(smiles):morgan[i]=generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(smi))
    tokenizer=AutoTokenizer.from_pretrained(str(args.chemberta_dir),local_files_only=True)
    chemberta=AutoModel.from_pretrained(str(args.chemberta_dir),local_files_only=True).eval().to(device)
    if int(chemberta.config.hidden_size)!=384:raise RuntimeError("Unexpected ChemBERTa hidden dimension")
    chem=np.zeros((len(smiles),384),dtype=np.float32)
    for start in range(0,len(smiles),CHEMBERTA_BATCH):
        batch_smiles=smiles[start:start+CHEMBERTA_BATCH]
        raw=tokenizer(batch_smiles,add_special_tokens=True,truncation=False,padding=False)["input_ids"]
        too_long=[i for i,x in enumerate(raw) if len(x)>MAX_TOKENS]
        if too_long:raise ValueError(f"ChemBERTa input exceeds {MAX_TOKENS} tokens; split/repair explicitly before feature extraction (batch row {too_long[0]})")
        batch=tokenizer(batch_smiles,add_special_tokens=True,truncation=False,padding=True,return_tensors="pt",return_special_tokens_mask=True)
        special=batch.pop("special_tokens_mask").to(device);batch={k:v.to(device) for k,v in batch.items()}
        with torch.inference_mode():
            if device.type=="cuda":
                with torch.autocast("cuda",dtype=torch.float16):h=chemberta(**batch).last_hidden_state.float()
            else:h=chemberta(**batch).last_hidden_state.float()
            mask=batch["attention_mask"].bool() & (~special.bool())
            z=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
        chem[start:start+len(batch_smiles)]=z.cpu().numpy()
        if (start//CHEMBERTA_BATCH+1)%20==0 or start+len(batch_smiles)==len(smiles):print("CHEMBERTA_ROWS",start+len(batch_smiles),len(smiles),flush=True)
    protein=esm_embeddings(sequences,device)
    arrays={"pair_id":frame.pair_id.to_numpy(dtype=str),"endpoint":frame.endpoint.to_numpy(dtype=str),
            "protein_embeddings":protein[pidx],"morgan_2048":morgan[cidx],"chemberta_mean_384":chem[cidx]}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,**arrays)
    meta={"status":"COMPLETE","input_sha256":file_sha(args.input),"output_sha256":file_sha(args.out),
          "rows":len(frame),"unique_smiles":len(smiles),"unique_sequences":len(sequences),
          "rdkit_version":rdBase.rdkitVersion,"transformers_version":transformers.__version__,"torch_version":torch.__version__,
          "device":str(device),"esm_checkpoint_sha256":file_sha(args.esm_checkpoint),
          "chemberta_model_dir":args.chemberta_dir.name,"esm_encoder":"ESM-2 650M layer 33; overlap-weighted residue mean; 1000-aa windows; stride 872",
          "chemberta_encoder":"DeepChem/ChemBERTa-77M-MLM; mean of non-special tokens; 384D; no truncation",
          "morgan":"RDKit Morgan radius 2, 2048 bits, includeChirality=True",
          "labels_read":False,"elapsed_s":round(time.time()-t0,2)}
    args.out.with_suffix(".manifest.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print("FEATURES_COMPLETE",json.dumps(meta,indent=2),flush=True)

if __name__=="__main__":main()

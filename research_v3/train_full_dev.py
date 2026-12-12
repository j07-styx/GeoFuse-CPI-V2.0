#!/usr/bin/env python3
"""Fit frozen V3 candidate ensembles on all clean BindingDB development rows."""
from __future__ import annotations
import argparse, hashlib, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from train import seqhash, sha
from model import Model

ROOT=Path(__file__).resolve().parent
CLEAN=ROOT/"data"/"stereoclean_GPCR_20261209"
DATA=CLEAN/"BINDINGDB_STEREOCLEAN_DEV_TRAIN_VAL_20261209.csv.gz"
SPLIT=CLEAN/"lofo_GPCR.npz"
GROUPS=CLEAN/"row_groups.csv.gz"
FEAT=ROOT/"features"/"bindingdb_features_stereoclean_20261209"
ESM=ROOT/"embeddings"/"BINDINGDB_ESM2_650M_LAYER33_EMBEDDINGS_GPU_V2.npz"
OUTROOT=ROOT/"checkpoints"
DEFAULT_EPOCHS={"morgan":1,"film":1,"chemberta_only":3,"morgan_chemberta_concat":2,"morgan_chemberta_gate":1}

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds",default="2931,2932,2933,2934,2935")
    ap.add_argument("--reps",default="morgan,film,chemberta_only,morgan_chemberta_concat,morgan_chemberta_gate")
    ap.add_argument("--batch",type=int,default=1024)
    ap.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    ap.add_argument("--run-id",default="full_development_20261212")
    ap.add_argument("--resume",action="store_true",help="Resume an existing run directory after verifying its manifest and checkpoint hashes")
    ap.add_argument("--morgan-epochs",type=int,default=DEFAULT_EPOCHS["morgan"])
    ap.add_argument("--film-epochs",type=int,default=DEFAULT_EPOCHS["film"])
    ap.add_argument("--chemberta-epochs",type=int,default=DEFAULT_EPOCHS["chemberta_only"])
    ap.add_argument("--concat-epochs",type=int,default=DEFAULT_EPOCHS["morgan_chemberta_concat"])
    ap.add_argument("--gate-epochs",type=int,default=DEFAULT_EPOCHS["morgan_chemberta_gate"])
    args=ap.parse_args()
    seeds=[int(x) for x in args.seeds.split(",")]
    reps=args.reps.split(",")
    if set(reps)-set(DEFAULT_EPOCHS):raise ValueError(f"Unsupported representations: {reps}")
    epochs={"morgan":args.morgan_epochs,"film":args.film_epochs,"chemberta_only":args.chemberta_epochs,"morgan_chemberta_concat":args.concat_epochs,"morgan_chemberta_gate":args.gate_epochs}
    if any(epochs[x]<1 for x in reps):raise ValueError("Epoch counts must be positive")
    required=[DATA,SPLIT,GROUPS,FEAT/"RUN.json",FEAT/"smiles_index.csv.gz",FEAT/"morgan_binary_2048.npy",FEAT/"chemberta_mean_fp16.npy",ESM]
    missing=[str(x) for x in required if not x.is_file()]
    if missing:raise FileNotFoundError("Missing V3 training assets: "+", ".join(missing))
    fr=json.loads((FEAT/"RUN.json").read_text(encoding="utf-8"))
    if fr.get("status")!="COMPLETE" or fr.get("truncated_smiles")!=0:raise RuntimeError("Feature cache incomplete or contains truncated SMILES")
    if fr.get("source_dev_sha256")!=sha(DATA):raise RuntimeError("Feature cache is not bound to this development data")
    sp=np.load(SPLIT,allow_pickle=False)
    df=pd.read_csv(DATA,low_memory=False).sort_values("pair_id").reset_index(drop=True)
    groups=pd.read_csv(GROUPS).sort_values("pair_id").reset_index(drop=True)
    if not np.array_equal(df.pair_id.to_numpy(),groups.pair_id.to_numpy()):raise RuntimeError("Development row/group alignment failure")
    if sha(DATA)!=json.loads((CLEAN/"MANIFEST.json").read_text())["data_sha256"]:raise RuntimeError("Development data hash mismatch")
    tr,va,te=(sp[k] for k in ("train","val","test"))
    if len(te)!=0:raise RuntimeError("A held-out test index was included in this trainer")
    if set(tr)&set(va) or len(np.union1d(tr,va))!=len(df):raise RuntimeError("Train/validation rows do not partition clean development set")
    dev=np.concatenate([tr,va]).astype(np.int64)
    if groups.iloc[dev].curated_family.eq("GPCR").any():raise RuntimeError("GPCR test family found in development rows")
    index=pd.read_csv(FEAT/"smiles_index.csv.gz")
    smiles=index.smiles_canonical.astype(str).tolist()
    smap={s:i for i,s in enumerate(smiles)}
    cidx=df.smiles_canonical.astype(str).map(smap)
    if cidx.isna().any():raise RuntimeError("A development compound is missing from feature cache")
    cidx=cidx.to_numpy(dtype=np.int64)
    mf=np.load(FEAT/"morgan_binary_2048.npy",mmap_mode="r")
    cb=np.load(FEAT/"chemberta_mean_fp16.npy",mmap_mode="r")
    if mf.shape!=(len(smiles),2048) or cb.shape!=(len(smiles),384):raise RuntimeError("Ligand feature shape mismatch")
    esm=np.load(ESM,allow_pickle=False)
    seqmap={k:i for i,k in enumerate(esm["embedded_sequence_sha256"].tolist())}
    pidx=df.target_sequence.map(seqhash).map(seqmap)
    if pidx.isna().any():raise RuntimeError("A development protein is missing from ESM2 cache")
    pidx=pidx.to_numpy(dtype=np.int64)
    device=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(4)
    p_np=esm["features"].astype(np.float32)
    p_np=p_np/np.maximum(np.linalg.norm(p_np,axis=1,keepdims=True),1e-8)*np.sqrt(1280.0)
    protein=torch.as_tensor(p_np,dtype=torch.float32,device=device)
    y=df.p_affinity_median.to_numpy(dtype=np.float32)
    ep=df.endpoint.map({"Kd":0,"Ki":1}).to_numpy(dtype=np.int64)
    if not np.isfinite(y[dev]).all() or not np.isin(ep[dev],[0,1]).all():raise RuntimeError("Invalid development affinity labels")
    mu=np.asarray([y[dev[ep[dev]==k]].mean() for k in (0,1)],dtype=np.float32)
    sd=np.asarray([y[dev[ep[dev]==k]].std() for k in (0,1)],dtype=np.float32).clip(1e-6)
    mu_t=torch.as_tensor(mu,device=device);sd_t=torch.as_tensor(sd,device=device)
    py=torch.as_tensor(y,dtype=torch.float32,device=device);pe=torch.as_tensor(ep,dtype=torch.long,device=device)
    def inputs(ix):
        ix=np.asarray(ix,dtype=np.int64)
        return (protein[pidx[ix]],torch.as_tensor(mf[cidx[ix]].astype(np.float32),device=device),
                torch.as_tensor(cb[cidx[ix]].astype(np.float32),device=device),
                torch.zeros((len(ix),128),dtype=torch.float32,device=device),pe[ix])
    out=OUTROOT/args.run_id
    run={"status":"RUNNING","model":"GeoFuse-CPI V3 research","architecture":"Five-seed comparison/refit of Morgan baseline, identity-initialized FiLM, ChemBERTa-only, Morgan+ChemBERTa concatenation, and protein-conditioned Morgan/ChemBERTa gate; V2 protein tower and shared trunk; endpoint-specific heads.",
         "source_dev_sha256":sha(DATA),"split_sha256":sha(SPLIT),"groups_sha256":sha(GROUPS),
         "feature_manifest_sha256":sha(FEAT/"RUN.json"),"esm_sha256":sha(ESM),
         "train_rows":int(len(dev)),"train_and_validation_combined":True,"gpcr_test_rows_in_training":0,
         "gpcr_test_labels_accessed":False,"seeds":seeds,"representations":reps,"fixed_epochs":{k:epochs[k] for k in reps},
         "epoch_selection":"Per-representation median best_epoch from five-seed family-retained GPCR-LOFO validation; Morgan=1, FiLM=1, ChemBERTa-only=3, Morgan+ChemBERTa concat=2, gated fusion=1; fixed before full-development refit.",
         "batch_size":args.batch,"device":device,"torch":torch.__version__,
         "endpoint_normalization":{"Kd":{"mean":float(mu[0]),"std":float(sd[0])},"Ki":{"mean":float(mu[1]),"std":float(sd[1])}},"checkpoints":{}}
    manifest=out/"RUN.json"
    if args.resume:
        if not manifest.is_file():raise FileNotFoundError(f"Cannot resume; manifest missing: {manifest}")
        prior=json.loads(manifest.read_text(encoding="utf-8"))
        for key in ("source_dev_sha256","split_sha256","groups_sha256","feature_manifest_sha256","esm_sha256","train_rows","seeds","representations","fixed_epochs","batch_size","device","torch","endpoint_normalization"):
            if prior.get(key)!=run.get(key):raise RuntimeError(f"Resume manifest mismatch for {key}: {prior.get(key)!r} != {run.get(key)!r}")
        for key,item in prior.get("checkpoints",{}).items():
            ck=out/f"{key}.pt"
            if not ck.is_file() or sha(ck)!=item.get("sha256"):raise RuntimeError(f"Existing checkpoint missing or hash mismatch: {ck}")
        run=prior
        run["status"]="RUNNING"
        run["resume_count"]=int(run.get("resume_count",0))+1
        print("RESUME_VERIFIED",len(run.get("checkpoints",{})),"checkpoints",flush=True)
    else:
        out.mkdir(parents=True,exist_ok=False)
        (manifest).write_text(json.dumps(run,indent=2),encoding="utf-8")
    for rep in reps:
        for seed in seeds:
            key=f"{rep}_{seed}"
            if key in run.get("checkpoints",{}):
                print("SKIP_VERIFIED_CHECKPOINT",key,flush=True)
                continue
            seed_all(seed);rng=np.random.default_rng(seed)
            model=Model(rep).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
            t0=time.time();history=[]
            for epoch in range(1,epochs[rep]+1):
                model.train();order=rng.permutation(dev);loss_sum=0.;steps=0
                for start in range(0,len(order),args.batch):
                    ix=order[start:start+args.batch];p,m,z,g,e=inputs(ix)
                    pred=model(p,m,z,g,e);truth=(py[ix]-mu_t[e])/sd_t[e]
                    terms=[F.mse_loss(pred[e==k],truth[e==k]) for k in (0,1) if (e==k).any()]
                    loss=torch.stack(terms).mean()
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
                    loss_sum+=float(loss.detach().cpu());steps+=1
                rec={"epoch":epoch,"train_loss":loss_sum/max(steps,1)};history.append(rec)
                print("EPOCH",rep,seed,rec,flush=True)
            ck=out/f"{rep}_{seed}.pt";torch.save(model.state_dict(),ck)
            run["checkpoints"][key]={"sha256":sha(ck),"elapsed_s":round(time.time()-t0,2),"history":history}
            (out/"RUN.json").write_text(json.dumps(run,indent=2),encoding="utf-8")
            print("CHECKPOINT_COMPLETE",rep,seed,sha(ck),flush=True)
    run["status"]="COMPLETE"
    (out/"RUN.json").write_text(json.dumps(run,indent=2),encoding="utf-8")
    print("FULL_DEVELOPMENT_TRAINING_COMPLETE",out,flush=True)

if __name__=="__main__":main()

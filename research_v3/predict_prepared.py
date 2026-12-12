#!/usr/bin/env python3
"""Five-seed GeoFuse-CPI V3 research predictor for prepared, label-free feature arrays."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from model import Model

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"/"stereoclean_GPCR_20261209"/"BINDINGDB_STEREOCLEAN_DEV_TRAIN_VAL_20261209.csv.gz"
SPLIT=ROOT/"data"/"stereoclean_GPCR_20261209"/"lofo_GPCR.npz"
CHECKPOINTS=ROOT/"checkpoints"/"gpcr_lofo_20261209"
SEEDS=(2931,2932,2933,2934,2935)
REP="chemberta_only"

def endpoint_scaling():
    frame=pd.read_csv(DATA,usecols=["p_affinity_median","endpoint"])
    split=np.load(SPLIT,allow_pickle=False)
    train=split["train"]
    y=frame.p_affinity_median.to_numpy(dtype=np.float32)
    ep=frame.endpoint.map({"Kd":0,"Ki":1}).to_numpy(dtype=np.int64)
    means=[];stds=[]
    for k in (0,1):
        values=y[train[ep[train]==k]]
        if len(values)<2: raise RuntimeError(f"Insufficient training values for endpoint {k}")
        means.append(float(values.mean()));stds.append(float(max(values.std(),1e-6)))
    return means,stds

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features",required=True,type=Path,help="NPZ with protein_embeddings, morgan_2048, chemberta_mean_384, endpoint; optional pair_id")
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    ap.add_argument("--checkpoint-dir",type=Path,default=CHECKPOINTS,help="Directory containing the five seed checkpoints and RUN.json")
    ap.add_argument("--representation",default=REP,choices=("morgan","film","chemberta_only","morgan_chemberta_concat","morgan_chemberta_gate"))
    ap.add_argument("--batch",type=int,default=2048,help="Inference batch size")
    args=ap.parse_args()
    if args.batch<1: raise ValueError("batch must be positive")
    if not args.features.is_file(): ap.error(f"Feature archive not found: {args.features}")
    if not DATA.is_file() or not SPLIT.is_file(): raise FileNotFoundError("V3 training data/split required to recover endpoint scaling")
    z=np.load(args.features,allow_pickle=False)
    required=("protein_embeddings","morgan_2048","chemberta_mean_384","endpoint")
    missing=[k for k in required if k not in z]
    if missing: raise ValueError(f"Missing feature arrays: {missing}")
    protein=np.asarray(z["protein_embeddings"],dtype=np.float32)
    morgan=np.asarray(z["morgan_2048"],dtype=np.float32)
    chemberta=np.asarray(z["chemberta_mean_384"],dtype=np.float32)
    endpoint=np.asarray(z["endpoint"]).astype(str)
    n=len(endpoint)
    if protein.shape!=(n,1280) or morgan.shape!=(n,2048) or chemberta.shape!=(n,384):
        raise ValueError(f"Unexpected feature shapes: protein={protein.shape}, Morgan={morgan.shape}, ChemBERTa={chemberta.shape}, N={n}")
    if not (np.isfinite(protein).all() and np.isfinite(morgan).all() and np.isfinite(chemberta).all()):
        raise ValueError("Non-finite input features")
    if not np.isin(endpoint,["Kd","Ki"]).all(): raise ValueError("endpoint must contain only Kd or Ki")
    norms=np.linalg.norm(protein,axis=1,keepdims=True)
    protein=(protein/np.maximum(norms,1e-8)*np.float32(np.sqrt(1280.0))).astype(np.float32)
    ep=np.asarray([0 if x=="Kd" else 1 for x in endpoint],dtype=np.int64)
    ckdir=args.checkpoint_dir
    manifest_path=ckdir/"RUN.json"
    run=json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    norm=run.get("endpoint_normalization")
    if norm:
        means=[float(norm["Kd"]["mean"]),float(norm["Ki"]["mean"])]
        stds=[float(norm["Kd"]["std"]),float(norm["Ki"]["std"])]
    else:
        means,stds=endpoint_scaling()
    seeds=run.get("seeds",run.get("completed_seeds",list(SEEDS)))
    if isinstance(seeds,str): seeds=[int(x) for x in seeds.split(",")]
    device=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    if device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(4)
    mu=np.asarray(means,dtype=np.float32)[ep]
    sd=np.asarray(stds,dtype=np.float32)[ep]
    preds=[]
    for seed in seeds:
        path=ckdir/f"{args.representation}_{seed}.pt"
        if not path.is_file(): raise FileNotFoundError(path)
        model=Model(args.representation).to(device)
        state=torch.load(path,map_location=device,weights_only=True)
        model.load_state_dict(state);model.eval()
        scaled=np.empty(n,dtype=np.float32)
        with torch.inference_mode():
            for start in range(0,n,args.batch):
                end=min(start+args.batch,n)
                p=torch.as_tensor(protein[start:end],dtype=torch.float32,device=device)
                m=torch.as_tensor(morgan[start:end],dtype=torch.float32,device=device)
                cb=torch.as_tensor(chemberta[start:end],dtype=torch.float32,device=device)
                g=torch.zeros((end-start,128),dtype=torch.float32,device=device)
                e=torch.as_tensor(ep[start:end],dtype=torch.long,device=device)
                scaled[start:end]=model(p,m,cb,g,e).cpu().numpy()
        preds.append(scaled*sd+mu)
    stack=np.stack(preds,axis=0)
    mean=stack.mean(axis=0);std=stack.std(axis=0,ddof=1)
    pair_id=np.asarray(z["pair_id"]).astype(str) if "pair_id" in z else np.arange(n).astype(str)
    out=pd.DataFrame({"pair_id":pair_id,"endpoint":endpoint,"prediction":mean,"seed_sd":std,"n_seeds":len(seeds),"model":"GeoFuse-CPI-V3 research","representation":args.representation})
    args.out.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(args.out,index=False)
    print(f"PREDICTIONS_WRITTEN rows={n} seeds={len(seeds)} device={device} run={run.get('run_id', ckdir.name)} output={args.out}")

if __name__=="__main__": main()

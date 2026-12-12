from pathlib import Path
import argparse,hashlib,json,random,time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr,spearmanr,rankdata

ROOT=Path(__file__).resolve().parent
CLEAN=ROOT/"data"/"stereoclean_GPCR_20261209"
DATA=CLEAN/"BINDINGDB_STEREOCLEAN_DEV_TRAIN_VAL_20261209.csv.gz"
SPLITS=CLEAN
FEAT=ROOT/"features"/"bindingdb_features_stereoclean_20261209"
ESM=ROOT/"embeddings"/"BINDINGDB_ESM2_650M_LAYER33_EMBEDDINGS_GPU_V2.npz"
OUTROOT=ROOT/"runs"
DEFAULT_REPS="morgan,film,chemberta_only,morgan_chemberta_concat,morgan_chemberta_gate"

def sha(path):
 h=hashlib.sha256()
 with open(path,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def normalize(s):
 return "".join(str(s).split()).upper().translate(str.maketrans("UBZO","XXXX"))
def seqhash(s):return hashlib.sha256(normalize(s).encode()).hexdigest()
def seed_all(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)

from model import Model

def ci(y,p):
 ranks=rankdata(p,method="dense").astype(int);bit=np.zeros(ranks.max()+2,dtype=np.int64)
 def prefix(k):
  n=0
  while k:n+=bit[k];k-=k&-k
  return n
 order=np.argsort(y,kind="stable");seen=num=den=i=0
 while i<len(order):
  j=i+1
  while j<len(order) and y[order[j]]==y[order[i]]:j+=1
  for k in order[i:j]:
   r=ranks[k];num+=prefix(r-1)+prefix(r);den+=seen
  for k in order[i:j]:
   r=ranks[k]
   while r<len(bit):bit[r]+=1;r+=r&-r
  seen+=j-i;i=j
 return float(num/(2*den)) if den else None

def macro_rmse(y,p,groups):
 err=(p-y)**2
 frame=pd.DataFrame({"g":groups,"e":err})
 return float(np.sqrt(frame.groupby("g",sort=False).e.mean()).mean())

def metrics(y,p,groups):
 err=p-y
 pr=float(pearsonr(y,p).statistic) if len(y)>1 and np.std(p)>0 and np.std(y)>0 else None
 sr=float(spearmanr(y,p).statistic) if len(y)>1 and np.std(p)>0 and np.std(y)>0 else None
 if pr is not None and not np.isfinite(pr):pr=None
 if sr is not None and not np.isfinite(sr):sr=None
 return {"n":int(len(y)),"pooled_rmse":float(np.sqrt(np.mean(err**2))),
  "pooled_mae":float(np.mean(np.abs(err))),"target_macro_rmse":macro_rmse(y,p,groups),
  "pearson":pr,"spearman":sr,"concordance_index":ci(y,p)}

def val_loss(pred,y,ep,va,sd):
 vals=[]
 for k in (0,1):
  mask=ep[va]==k
  if mask.any():vals.append(float(np.mean(((pred[mask]-y[va[mask]])/sd[k])**2)))
 return float(np.mean(vals))

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--seeds",default="2931,2932,2933,2934,2935")
 ap.add_argument("--reps",default=DEFAULT_REPS)
 ap.add_argument("--epochs",type=int,default=20)
 ap.add_argument("--batch",type=int,default=1024)
 ap.add_argument("--patience",type=int,default=5)
 ap.add_argument("--lr",type=float,default=.001)
 ap.add_argument("--run-id",default="v3_joint_chemberta")
 ap.add_argument("--device",default="auto",choices=["auto","cuda","cpu"])
 ap.add_argument("--dataset-dir",type=Path,default=CLEAN,help="Directory containing the label-bearing train/validation table, row_groups.csv.gz, and MANIFEST.json")
 ap.add_argument("--split-name",default="lofo_GPCR",help="Split key and NPZ filename stem inside dataset-dir")
 args=ap.parse_args()
 reps=args.reps.split(",");seeds=[int(x) for x in args.seeds.split(",")]
 allowed=set(DEFAULT_REPS.split(","))
 if not set(reps)<=allowed:raise ValueError(f"Unsupported reps: {reps}")
 dataset_dir=args.dataset_dir.resolve()
 data_path=dataset_dir/DATA.name
 groups_path=dataset_dir/"row_groups.csv.gz"
 split_path=dataset_dir/f"{args.split_name}.npz"
 manifest_path=dataset_dir/"MANIFEST.json"
 if not (data_path.exists() and groups_path.exists() and split_path.exists() and manifest_path.exists() and (FEAT/"RUN.json").exists() and ESM.exists()):
  raise FileNotFoundError("Dataset directory, split, manifest, complete feature cache and ESM embeddings are required")
 manifest=json.loads(manifest_path.read_text())
 fr=json.loads((FEAT/"RUN.json").read_text())
 if fr.get("status")!="COMPLETE" or fr.get("truncated_smiles")!=0:raise RuntimeError("ChemBERTa cache/long-SMILES repair incomplete")
 source_dev_sha=manifest.get("source_data_sha256",manifest.get("data_sha256"))
 if fr.get("source_dev_sha256")!=source_dev_sha or fr.get("source_test_metadata_sha256")!=sha(CLEAN/"GPCR_TEST_STEREOCLEAN_METADATA_20261209.csv.gz"):
  raise RuntimeError("Feature cache source hashes do not match the source development dataset")
 out=OUTROOT/args.run_id;out.mkdir(parents=True,exist_ok=False)
 if sha(data_path)!=manifest["data_sha256"]:raise RuntimeError("Development data SHA mismatch")
 if manifest.get("groups_sha256") and sha(groups_path)!=manifest["groups_sha256"]:raise RuntimeError("Row-group SHA mismatch")
 df=pd.read_csv(data_path,low_memory=False).sort_values("pair_id").reset_index(drop=True)
 groups=pd.read_csv(groups_path).sort_values("pair_id").reset_index(drop=True)
 if not np.array_equal(df.pair_id.to_numpy(),groups.pair_id.to_numpy()):raise RuntimeError("Row/group alignment mismatch")
 sp=np.load(split_path,allow_pickle=False)
 tr,va,te=[sp[k] for k in ("train","val","test")]
 if len(te)!=0:raise RuntimeError("Development trainer must not contain held-out test rows")
 if set(tr)&set(va) or len(np.union1d(tr,va))!=len(df):raise RuntimeError("Train/validation indices must partition the label-bearing development table")
 for k,ix in zip(("train","val","test"),(tr,va,te)):
  if not np.array_equal(sp[k+"_pair_id"],df.iloc[ix].pair_id.to_numpy(dtype=str)):raise RuntimeError(f"{k} pair-ID alignment mismatch")
 heldout_family=manifest.get("heldout_family")
 if heldout_family and groups.iloc[np.r_[tr,va]].curated_family.eq(heldout_family).any():raise RuntimeError(f"Held-out family {heldout_family} found in train/validation")
 if not heldout_family and groups.iloc[np.r_[tr,va]].curated_family.eq("GPCR").any():raise RuntimeError("GPCR found in train/validation")
 if groups.iloc[va].homology_cluster.isin(groups.iloc[tr].homology_cluster).any():raise RuntimeError("Protein homology cluster crosses train/validation")
 index=pd.read_csv(FEAT/"smiles_index.csv.gz")
 smiles=index.smiles_canonical.astype(str).tolist()
 if len(smiles)!=len(set(smiles)):raise RuntimeError("Duplicate exact SMILES feature key")
 smi_map={s:i for i,s in enumerate(smiles)}
 cidx=df.smiles_canonical.astype(str).map(smi_map)
 if cidx.isna().any():raise RuntimeError("Clean development SMILES missing from cache")
 cidx=cidx.to_numpy(dtype=np.int64)
 mf=np.load(FEAT/"morgan_binary_2048.npy",mmap_mode="r")
 cb=np.load(FEAT/"chemberta_mean_fp16.npy",mmap_mode="r")
 if mf.shape!=(len(smiles),2048) or cb.shape!=(len(smiles),384):raise RuntimeError("Feature shape mismatch")
 esm=np.load(ESM,allow_pickle=False);seqmap={k:i for i,k in enumerate(esm["embedded_sequence_sha256"].tolist())}
 pidx=df.target_sequence.map(seqhash).map(seqmap)
 if pidx.isna().any():raise RuntimeError("Missing ESM2 embedding for a development construct")
 pidx=pidx.to_numpy(dtype=np.int64)
 device=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
 if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
 torch.set_num_threads(4)
 protein_np=esm["features"].astype(np.float32)
 protein_np=protein_np/np.maximum(np.linalg.norm(protein_np,axis=1,keepdims=True),1e-8)*np.sqrt(1280.0)
 protein=torch.as_tensor(protein_np,dtype=torch.float32,device=device)
 y=df.p_affinity_median.to_numpy(dtype=np.float32)
 ep=df.endpoint.map({"Kd":0,"Ki":1}).to_numpy(dtype=np.int64)
 if not np.isfinite(y).all() or not np.isin(ep,[0,1]).all():raise RuntimeError("Invalid dev labels")
 py=torch.as_tensor(y,dtype=torch.float32,device=device);pe=torch.as_tensor(ep,dtype=torch.long,device=device)
 mu=np.asarray([y[tr[ep[tr]==k]].mean() for k in (0,1)],dtype=np.float32)
 sd=np.asarray([y[tr[ep[tr]==k]].std() for k in (0,1)],dtype=np.float32).clip(1e-6)
 mu_t=torch.as_tensor(mu,device=device);sd_t=torch.as_tensor(sd,device=device)
 def inputs(ix):
  ix=np.asarray(ix,dtype=np.int64)
  p=protein[pidx[ix]]
  m=torch.as_tensor(mf[cidx[ix]].astype(np.float32),device=device)
  z=torch.as_tensor(cb[cidx[ix]].astype(np.float32),device=device)
  g=torch.zeros((len(ix),128),dtype=torch.float32,device=device)
  e=pe[ix]
  return p,m,z,g,e
 def predict(model,ix):
  model.eval();outp=[]
  with torch.inference_mode():
   for batch_ix in np.array_split(np.asarray(ix,dtype=np.int64),max(1,int(np.ceil(len(ix)/2048)))):
    p,m,z,g,e=inputs(batch_ix)
    outp.append((model(p,m,z,g,e)*sd_t[e]+mu_t[e]).cpu().numpy())
  return np.concatenate(outp) if outp else np.empty(0,dtype=np.float32)
 def save_val(rep,seed,pred):
  np.savez_compressed(out/f"lofo_GPCR__{rep}__{seed}_val.npz",
   pair_id=df.iloc[va].pair_id.to_numpy(dtype=str),row_index=va,y=y[va],pred=pred,
   endpoint=ep[va],sequence_sha256=df.iloc[va].sequence_sha256.to_numpy(dtype=str))
 run_args=vars(args).copy();run_args["dataset_dir"]=str(args.dataset_dir)
 run={
  "status":"RUNNING","args":run_args,"device":device,"torch":torch.__version__,
  "data_sha256":sha(data_path),"split_manifest_sha256":sha(manifest_path),
  "split_name":args.split_name,"split_sha256":manifest["splits"][args.split_name]["split_sha256"],
  "heldout_family":manifest.get("heldout_family"),
  "feature_manifest_sha256":sha(FEAT/"RUN.json"),"long_smiles_repair_sha256":sha(FEAT/"LONG_SMILES_REPAIR.json"),
  "esm_sha256":sha(ESM),"train_rows":len(tr),"validation_rows":len(va),"test_rows_in_training_process":0,
  "train_families":groups.iloc[tr].curated_family.value_counts().to_dict(),
  "validation_families":groups.iloc[va].curated_family.value_counts().to_dict(),
  "target_macro_group":"exact protein construct sequence_sha256",
  "test_labels_accessed":False,
  "endpoint_normalization":{"Kd":{"mean":float(mu[0]),"std":float(sd[0])},"Ki":{"mean":float(mu[1]),"std":float(sd[1])}},
  "architectures":{
   "morgan":"Original V2.0-style Morgan + ESM2 tower and fusion.",
   "film":"Morgan-conditioned identity-initialized FiLM modulation of protein latent.",
   "chemberta_only":"ChemBERTa 384->128 ligand tower + ESM2.",
   "morgan_chemberta_concat":"Morgan 2048->64 and ChemBERTa 384->64, concatenated then projected.",
   "morgan_chemberta_gate":"Protein-conditioned sigmoid gate between 64-d Morgan and ChemBERTa ligand embeddings."
  }
 }
 (out/"RUN.json").write_text(json.dumps(run,indent=2),encoding="utf-8")
 results=[]
 for seed in seeds:
  for rep in reps:
   seed_all(seed);rng=np.random.default_rng(seed)
   model=Model(rep).to(device);opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.0001)
   best=float("inf");best_state=None;best_epoch=0;stale=0;history=[];t0=time.time()
   for epoch in range(1,args.epochs+1):
    model.train();order=rng.permutation(tr);loss_sum=0.;steps=0
    for start in range(0,len(order),args.batch):
     ix=order[start:start+args.batch];p,m,z,g,e=inputs(ix)
     pred=model(p,m,z,g,e);truth=(py[ix]-mu_t[e])/sd_t[e]
     terms=[F.mse_loss(pred[e==k],truth[e==k]) for k in (0,1) if (e==k).any()]
     loss=torch.stack(terms).mean()
     opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
     loss_sum+=float(loss.detach().cpu());steps+=1
    vp=predict(model,va);vl=val_loss(vp,y,ep,va,sd)
    history.append({"epoch":epoch,"train_loss":loss_sum/max(steps,1),"val_endpoint_mse":vl})
    print("EPOCH",rep,seed,history[-1],flush=True)
    if vl<best-1e-5:
     best=vl;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};best_epoch=epoch;stale=0
    else:stale+=1
    if stale>=args.patience:break
   if best_state is None:raise RuntimeError(f"No valid checkpoint for {rep}/{seed}")
   model.load_state_dict(best_state);vp=predict(model,va)
   torch.save(best_state,out/f"{rep}_{seed}.pt")
   save_val(rep,seed,vp)
   vm={}
   group=df.iloc[va].sequence_sha256.to_numpy(dtype=str)
   for k,name in enumerate(("Kd","Ki")):
    mask=ep[va]==k
    if mask.sum()>1:vm[name]=metrics(y[va][mask],vp[mask],group[mask])
   rec={"rep":rep,"seed":seed,"best_epoch":best_epoch,"best_val_endpoint_mse":best,
        "parameter_count":sum(p.numel() for p in model.parameters()),"elapsed_s":round(time.time()-t0,1),
        "validation_metrics":vm,"history":history}
   results.append(rec)
   with (out/"RESULTS.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(rec,allow_nan=False)+"\n")
   print("RESULT",json.dumps(rec,allow_nan=False),flush=True)
 run.update({"status":"COMPLETE","completed_seeds":seeds,"completed_reps":reps,
  "completed_models":len(results),"results_file_sha256":sha(out/"RESULTS.jsonl")})
 (out/"RUN.json").write_text(json.dumps(run,indent=2),encoding="utf-8")
 print("RUN_COMPLETE",json.dumps({"output":str(out),"seeds":seeds,"reps":reps,"models":len(results),"test_labels_accessed":False},indent=2),flush=True)

if __name__=="__main__":main()

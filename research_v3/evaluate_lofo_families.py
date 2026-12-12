from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from model import Model
from train import seqhash, sha, metrics

ROOT=Path(__file__).resolve().parent
CLEAN=ROOT/'data'/'stereoclean_GPCR_20261209'
DATA=CLEAN/'BINDINGDB_STEREOCLEAN_DEV_TRAIN_VAL_20261209.csv.gz'
SPLIT=CLEAN/'lofo_GPCR.npz'
GROUPS=CLEAN/'row_groups.csv.gz'
FEAT=ROOT/'features'/'bindingdb_features_stereoclean_20261209'
ESM=ROOT/'embeddings'/'BINDINGDB_ESM2_650M_LAYER33_EMBEDDINGS_GPU_V2.npz'
DEFAULT_RUN=ROOT/'checkpoints'/'gpcr_lofo_20261209'

def main():
 ap=argparse.ArgumentParser(description='Family-stratified evaluation of frozen V3 GPCR-LOFO validation checkpoints; never loads held-out test labels.')
 ap.add_argument('--run-dir',type=Path,default=DEFAULT_RUN)
 ap.add_argument('--output',type=Path,default=None)
 ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
 args=ap.parse_args()
 manifest=json.loads((args.run_dir/'RUN.json').read_text(encoding='utf-8'))
 if manifest.get('status')!='COMPLETE' or not manifest.get('test_labels_accessed') is False: raise RuntimeError('Source run is incomplete or does not certify test-label isolation')
 if len(manifest.get('completed_seeds',[]))!=5 or len(manifest.get('completed_reps',[]))!=5: raise RuntimeError('Expected complete five-seed/five-representation LOFO run')
 for path,expected,key in [(DATA,manifest['data_sha256'],'data'),(SPLIT,manifest['split_sha256'],'split'),(FEAT/'RUN.json',manifest['feature_manifest_sha256'],'features'),(ESM,manifest['esm_sha256'],'ESM')]:
  if sha(path)!=expected: raise RuntimeError(f'{key} hash mismatch: {path}')
 if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
 torch.set_num_threads(4); device=args.device
 df=pd.read_csv(DATA,low_memory=False).sort_values('pair_id').reset_index(drop=True)
 groups=pd.read_csv(GROUPS).sort_values('pair_id').reset_index(drop=True)
 if not np.array_equal(df.pair_id.to_numpy(),groups.pair_id.to_numpy()): raise RuntimeError('pair_id alignment failure')
 sp=np.load(SPLIT,allow_pickle=False); tr,va,te=(sp[k] for k in ('train','val','test'))
 if len(te)!=0: raise RuntimeError('LOFO validation evaluator refuses any test indices')
 if not np.array_equal(sp['val_pair_id'],df.iloc[va].pair_id.to_numpy(dtype=str)): raise RuntimeError('validation pair ID mismatch')
 # All evaluation is restricted to the frozen validation index.
 val_groups=groups.iloc[va].reset_index(drop=True)
 y=df.p_affinity_median.to_numpy(dtype=np.float32); ep=df.endpoint.map({'Kd':0,'Ki':1}).to_numpy(dtype=np.int64)
 mu=np.asarray([y[tr[ep[tr]==k]].mean() for k in (0,1)],dtype=np.float32)
 sd=np.asarray([y[tr[ep[tr]==k]].std() for k in (0,1)],dtype=np.float32).clip(1e-6)
 index=pd.read_csv(FEAT/'smiles_index.csv.gz'); smiles=index.smiles_canonical.astype(str).tolist(); smap={s:i for i,s in enumerate(smiles)}
 cidx=df.smiles_canonical.astype(str).map(smap)
 if cidx.isna().any(): raise RuntimeError('Missing validation ligand features')
 cidx=cidx.to_numpy(dtype=np.int64)
 mf=np.load(FEAT/'morgan_binary_2048.npy',mmap_mode='r'); cb=np.load(FEAT/'chemberta_mean_fp16.npy',mmap_mode='r')
 esm=np.load(ESM,allow_pickle=False); seqmap={k:i for i,k in enumerate(esm['embedded_sequence_sha256'].tolist())}
 pidx=df.target_sequence.map(seqhash).map(seqmap)
 if pidx.isna().any(): raise RuntimeError('Missing validation ESM embedding')
 pidx=pidx.to_numpy(dtype=np.int64)
 p_np=esm['features'].astype(np.float32); p_np=p_np/np.maximum(np.linalg.norm(p_np,axis=1,keepdims=True),1e-8)*np.sqrt(1280.0)
 protein=torch.as_tensor(p_np,dtype=torch.float32,device=device)
 mu_t=torch.as_tensor(mu,device=device); sd_t=torch.as_tensor(sd,device=device)
 def predict(model,ix):
  model.eval(); chunks=[]
  with torch.inference_mode():
   for start in range(0,len(ix),2048):
    ids=ix[start:start+2048]; e=torch.as_tensor(ep[ids],dtype=torch.long,device=device)
    p=protein[pidx[ids]]; m=torch.as_tensor(mf[cidx[ids]].astype(np.float32),device=device)
    z=torch.as_tensor(cb[cidx[ids]].astype(np.float32),device=device)
    g=torch.zeros((len(ids),128),dtype=torch.float32,device=device)
    pred=model(p,m,z,g,e)*sd_t[e]+mu_t[e]
    chunks.append(pred.cpu().numpy())
  return np.concatenate(chunks)
 records=[]
 for rep in manifest['completed_reps']:
  for seed in manifest['completed_seeds']:
   key=f'{rep}_{seed}'; ck=args.run_dir/f'{key}.pt'
   expected=manifest.get('checkpoint_hashes',{}).get(key)
   # Older run manifests keep per-checkpoint hashes in their checkpoint metadata.
   if expected is None: expected=manifest.get('checkpoints',{}).get(key,{}).get('sha256')
   if not ck.is_file() or (expected and sha(ck)!=expected): raise RuntimeError(f'Checkpoint missing/hash mismatch: {key}')
   model=Model(rep).to(device); state=torch.load(ck,map_location=device,weights_only=True); model.load_state_dict(state)
   pred=predict(model,va)
   for fam in sorted(val_groups.curated_family.unique()):
    fm=(val_groups.curated_family.to_numpy()==fam)
    for k,endpoint in enumerate(('Kd','Ki')):
     mask=fm & (ep[va]==k)
     if mask.sum()<2: continue
     row=metrics(y[va][mask],pred[mask],val_groups.homology_cluster.to_numpy()[mask])
     records.append({'representation':rep,'seed':int(seed),'family':str(fam),'endpoint':endpoint,**row})
   print('EVALUATED',key,flush=True)
 result={'status':'COMPLETE','source_run':str(args.run_dir),'source_data_sha256':manifest['data_sha256'],'source_split_sha256':manifest['split_sha256'],'validation_rows':int(len(va)),'heldout_test_rows_loaded':0,'heldout_test_labels_accessed':False,'grouping':'curated_family x endpoint; macro RMSE groups are homology_cluster','metrics':records}
 out=args.output or (args.run_dir/'FAMILY_STRATIFIED_VALIDATION.json')
 out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
 print('WROTE',out,'RECORDS',len(records),flush=True)

if __name__=='__main__': main()

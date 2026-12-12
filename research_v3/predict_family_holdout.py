from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from model import Model
from train import seqhash, sha

ROOT=Path(__file__).resolve().parent
FEAT=ROOT/'features'/'bindingdb_features_stereoclean_20261209'
ESM=ROOT/'embeddings'/'BINDINGDB_ESM2_650M_LAYER33_EMBEDDINGS_GPU_V2.npz'

def main():
 ap=argparse.ArgumentParser(description='Generate label-blind predictions for a physically separate held-family metadata file.')
 ap.add_argument('--dataset-dir',type=Path,required=True)
 ap.add_argument('--run-dir',type=Path,required=True)
 ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
 ap.add_argument('--batch',type=int,default=2048)
 args=ap.parse_args()
 ds=args.dataset_dir.resolve(); rd=args.run_dir.resolve()
 dm=json.loads((ds/'MANIFEST.json').read_text()); rm=json.loads((rd/'RUN.json').read_text())
 family=dm['heldout_family']; meta_path=ds/f'{family.upper()}_HELDOUT_METADATA.csv.gz'
 if rm.get('status')!='COMPLETE': raise RuntimeError('Training run is not complete')
 if rm.get('heldout_family')!=family: raise RuntimeError('Training run and metadata held-out family do not match')
 if rm.get('test_labels_accessed') is not False: raise RuntimeError('Training run does not certify held-out-label isolation')
 if sha(meta_path)!=dm['heldout_metadata_sha256']: raise RuntimeError('Held-out metadata hash mismatch')
 if rm.get('data_sha256')!=dm['data_sha256'] or rm.get('split_sha256')!=dm['split_sha256']: raise RuntimeError('Training run does not match held-out split manifest')
 if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
 torch.set_num_threads(4); device=args.device
 meta=pd.read_csv(meta_path,low_memory=False)
 forbidden={'p_affinity_median','p_affinity','affinity','label','target'}
 if forbidden.intersection(meta.columns): raise RuntimeError('Held-out metadata contains a forbidden label column')
 if meta.pair_id.duplicated().any(): raise RuntimeError('Duplicate held-out pair_id')
 if not set(meta.endpoint.astype(str))<= {'Kd','Ki'}: raise RuntimeError('Unexpected endpoint in held-out metadata')
 fr=json.loads((FEAT/'RUN.json').read_text())
 if fr.get('status')!='COMPLETE' or fr.get('truncated_smiles')!=0: raise RuntimeError('Feature cache incomplete')
 if fr.get('source_dev_sha256')!=dm['source_data_sha256']: raise RuntimeError('Feature cache is not bound to the same source dataset')
 index=pd.read_csv(FEAT/'smiles_index.csv.gz'); smiles=index.smiles_canonical.astype(str).tolist(); smap={s:i for i,s in enumerate(smiles)}
 cidx=meta.smiles_canonical.astype(str).map(smap)
 if cidx.isna().any(): raise RuntimeError('Held-out ligand missing from feature cache')
 cidx=cidx.to_numpy(dtype=np.int64)
 mf=np.load(FEAT/'morgan_binary_2048.npy',mmap_mode='r'); cb=np.load(FEAT/'chemberta_mean_fp16.npy',mmap_mode='r')
 esm=np.load(ESM,allow_pickle=False); seqmap={k:i for i,k in enumerate(esm['embedded_sequence_sha256'].tolist())}
 pidx=meta.target_sequence.map(seqhash).map(seqmap)
 if pidx.isna().any(): raise RuntimeError('Held-out protein missing from ESM cache')
 pidx=pidx.to_numpy(dtype=np.int64)
 p_np=esm['features'].astype(np.float32); p_np=p_np/np.maximum(np.linalg.norm(p_np,axis=1,keepdims=True),1e-8)*np.sqrt(1280.0)
 protein=torch.as_tensor(p_np,dtype=torch.float32,device=device)
 ep=meta.endpoint.map({'Kd':0,'Ki':1}).to_numpy(dtype=np.int64)
 norm=rm['endpoint_normalization']; mu=np.asarray([norm['Kd']['mean'],norm['Ki']['mean']],dtype=np.float32); sd=np.asarray([norm['Kd']['std'],norm['Ki']['std']],dtype=np.float32)
 mu_t=torch.as_tensor(mu,device=device); sd_t=torch.as_tensor(sd,device=device); e_t=torch.as_tensor(ep,dtype=torch.long,device=device)
 output=meta[['pair_id','uniprot_id','sequence_sha256','curated_family','homology_cluster','endpoint']].copy()
 checkpoint_hashes={};
 for rep in rm['completed_reps']:
  seed_predictions=[]
  for seed in rm['completed_seeds']:
   key=f'{rep}_{seed}'; ck=rd/f'{key}.pt'
   if not ck.is_file(): raise FileNotFoundError(f'Missing checkpoint {key}')
   checkpoint_hashes[key]=sha(ck)
   model=Model(rep).to(device); model.load_state_dict(torch.load(ck,map_location=device,weights_only=True)); model.eval()
   pred=np.empty(len(meta),dtype=np.float32)
   with torch.inference_mode():
    for start in range(0,len(meta),args.batch):
     ids=np.arange(start,min(start+args.batch,len(meta)),dtype=np.int64); e=e_t[ids]
     p=protein[pidx[ids]]; m=torch.as_tensor(mf[cidx[ids]].astype(np.float32),device=device)
     z=torch.as_tensor(cb[cidx[ids]].astype(np.float32),device=device)
     g=torch.zeros((len(ids),128),dtype=torch.float32,device=device)
     pred[ids]=(model(p,m,z,g,e)*sd_t[e]+mu_t[e]).cpu().numpy()
   col=f'pred_{rep}_{seed}'; output[col]=pred; seed_predictions.append(pred)
   print('PREDICTED',key,flush=True)
  output[f'pred_{rep}_ensemble']=np.mean(np.stack(seed_predictions),axis=0)
 out_csv=rd/f'{family.upper()}_HELDOUT_PREDICTIONS.csv.gz'; output.to_csv(out_csv,index=False,compression='gzip')
 result={'status':'COMPLETE','heldout_family':family,'rows':int(len(output)),'prediction_sha256':sha(out_csv),'metadata_sha256':sha(meta_path),'source_dataset_sha256':dm['source_data_sha256'],'training_data_sha256':rm['data_sha256'],'split_sha256':rm['split_sha256'],'feature_manifest_sha256':sha(FEAT/'RUN.json'),'esm_sha256':sha(ESM),'checkpoint_sha256':checkpoint_hashes,'heldout_labels_loaded':False,'heldout_labels_accessed':False,'prediction_file':str(out_csv)}
 (rd/f'{family.upper()}_HELDOUT_PREDICTIONS.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print('PREDICTIONS_FROZEN',json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()

from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from model import Model

ROOT=Path(__file__).resolve().parent

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser(description='Freeze label-blind GPCR predictions from the full-development V3 ensemble.')
 ap.add_argument('--features',type=Path,required=True);ap.add_argument('--metadata',type=Path,required=True)
 ap.add_argument('--checkpoint-dir',type=Path,required=True);ap.add_argument('--output-dir',type=Path,required=True)
 ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--batch',type=int,default=2048)
 a=ap.parse_args(); ckdir=a.checkpoint_dir.resolve(); outdir=a.output_dir.resolve()
 run=json.loads((ckdir/'RUN.json').read_text()); fm=json.loads(a.features.with_name('GPCR_TEST_FEATURES.json').read_text())
 if run.get('status')!='COMPLETE' or run.get('gpcr_test_labels_accessed') is not False:raise RuntimeError('Full-development run is incomplete or does not certify GPCR label isolation')
 if fm.get('status')!='COMPLETE' or fm.get('labels_accessed') is not False:raise RuntimeError('GPCR feature manifest does not certify label-blind preparation')
 if sha(a.features)!=fm['feature_archive_sha256'] or sha(a.metadata)!=fm['source_metadata_sha256']:raise RuntimeError('Feature/metadata hash mismatch')
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 if a.batch<1:raise ValueError('batch must be positive')
 torch.set_num_threads(4);device=a.device
 meta=pd.read_csv(a.metadata,low_memory=False)
 forbidden={'p_affinity_median','p_affinity','affinity','label','target'}
 if forbidden.intersection(meta.columns):raise RuntimeError('GPCR metadata unexpectedly contains labels')
 z=np.load(a.features,allow_pickle=False)
 pair=z['pair_id'].astype(str);endpoint=z['endpoint'].astype(str)
 if not np.array_equal(pair,meta.pair_id.astype(str).to_numpy()) or not np.array_equal(endpoint,meta.endpoint.astype(str).to_numpy()):raise RuntimeError('Feature/metadata pair alignment failure')
 protein=np.asarray(z['protein_embeddings'],dtype=np.float32); morgan=np.asarray(z['morgan_2048'],dtype=np.float32); chem=np.asarray(z['chemberta_mean_384'],dtype=np.float32)
 n=len(pair)
 if protein.shape!=(n,1280) or morgan.shape!=(n,2048) or chem.shape!=(n,384):raise RuntimeError('Unexpected feature dimensions')
 if not (np.isfinite(protein).all() and np.isfinite(morgan).all() and np.isfinite(chem).all()):raise RuntimeError('Non-finite GPCR features')
 protein=protein/np.maximum(np.linalg.norm(protein,axis=1,keepdims=True),1e-8)*np.sqrt(1280.0)
 ep=np.asarray([0 if e=='Kd' else 1 for e in endpoint],dtype=np.int64)
 norm=run['endpoint_normalization'];mu=np.asarray([norm['Kd']['mean'],norm['Ki']['mean']],dtype=np.float32);sd=np.asarray([norm['Kd']['std'],norm['Ki']['std']],dtype=np.float32)
 mu_t=torch.as_tensor(mu,device=device);sd_t=torch.as_tensor(sd,device=device)
 output=meta[['pair_id','uniprot_id','sequence_sha256','curated_family','homology_cluster','compound_key','scaffold_key','endpoint']].copy()
 checkpoint_hashes={}
 for rep in run['representations']:
  seed_preds=[]
  for seed in run['seeds']:
   key=f'{rep}_{seed}';ck=ckdir/f'{key}.pt'
   if not ck.is_file():raise FileNotFoundError(ck)
   expected=run.get('checkpoints',{}).get(key,{}).get('sha256')
   actual=sha(ck)
   if expected and actual!=expected:raise RuntimeError(f'Checkpoint hash mismatch: {key}')
   checkpoint_hashes[key]=actual
   model=Model(rep).to(device);model.load_state_dict(torch.load(ck,map_location=device,weights_only=True));model.eval()
   pred=np.empty(n,dtype=np.float32)
   with torch.inference_mode():
    for start in range(0,n,a.batch):
     end=min(start+a.batch,n);e=torch.as_tensor(ep[start:end],dtype=torch.long,device=device)
     p=torch.as_tensor(protein[start:end],dtype=torch.float32,device=device)
     m=torch.as_tensor(morgan[start:end],dtype=torch.float32,device=device)
     c=torch.as_tensor(chem[start:end],dtype=torch.float32,device=device)
     g=torch.zeros((end-start,128),dtype=torch.float32,device=device)
     pred[start:end]=(model(p,m,c,g,e)*sd_t[e]+mu_t[e]).cpu().numpy()
   output[f'pred_{rep}_{seed}']=pred;seed_preds.append(pred)
   print('PREDICTED',key,flush=True)
  output[f'pred_{rep}_ensemble']=np.mean(np.stack(seed_preds),axis=0)
 outdir.mkdir(parents=True,exist_ok=True);csv_path=outdir/'GPCR_TEST_PREDICTIONS.csv.gz'
 if csv_path.exists():raise FileExistsError(csv_path)
 output.to_csv(csv_path,index=False,compression='gzip')
 manifest={'status':'COMPLETE','rows':int(n),'representations':run['representations'],'seeds':run['seeds'],
  'prediction_sha256':sha(csv_path),'feature_archive_sha256':sha(a.features),'source_metadata_sha256':sha(a.metadata),
  'training_run_manifest_sha256':sha(ckdir/'RUN.json'),'training_data_sha256':run['source_dev_sha256'],
  'split_sha256':run['split_sha256'],'checkpoint_sha256':checkpoint_hashes,
  'labels_loaded':False,'labels_accessed':False,'heldout_family':'GPCR','endpoints':pd.Series(endpoint).value_counts().to_dict()}
 (outdir/'GPCR_TEST_PREDICTIONS.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 print('GPCR_PREDICTIONS_FROZEN',json.dumps(manifest,indent=2),flush=True)
if __name__=='__main__':main()

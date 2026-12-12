from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, rankdata

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'data'/'stereoclean_GPCR_20261209'/'BINDINGDB_STEREOCLEAN_DEV_TRAIN_VAL_20261209.csv.gz'

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def ci(y,p):
 ranks=rankdata(p,method='dense').astype(int); bit=np.zeros(ranks.max()+2,dtype=np.int64)
 def prefix(k):
  n=0
  while k: n+=bit[k]; k-=k&-k
  return n
 order=np.argsort(y,kind='stable'); seen=num=den=i=0
 while i<len(order):
  j=i+1
  while j<len(order) and y[order[j]]==y[order[i]]: j+=1
  for k in order[i:j]:
   r=ranks[k]; num+=prefix(r-1)+prefix(r); den+=seen
  for k in order[i:j]:
   r=ranks[k]
   while r<len(bit): bit[r]+=1; r+=r&-r
  seen+=j-i; i=j
 return float(num/(2*den)) if den else None
def metrics(y,p,groups):
 e=p-y
 pr=float(pearsonr(y,p).statistic) if len(y)>1 and np.std(p)>0 and np.std(y)>0 else None
 sr=float(spearmanr(y,p).statistic) if len(y)>1 and np.std(p)>0 and np.std(y)>0 else None
 frame=pd.DataFrame({'g':groups,'e':e**2})
 macro=float(np.sqrt(frame.groupby('g',sort=False).e.mean()).mean())
 return {'n':int(len(y)),'pooled_rmse':float(np.sqrt(np.mean(e**2))),'pooled_mae':float(np.mean(np.abs(e))),
  'target_macro_rmse':macro,'pearson':pr if pr is None or np.isfinite(pr) else None,
  'spearman':sr if sr is None or np.isfinite(sr) else None,'concordance_index':ci(y,p)}

def main():
 ap=argparse.ArgumentParser(description='One-time evaluation after label-blind held-family predictions are frozen.')
 ap.add_argument('--dataset-dir',type=Path,required=True); ap.add_argument('--run-dir',type=Path,required=True)
 ap.add_argument('--source-data',type=Path,default=SOURCE); a=ap.parse_args()
 ds=a.dataset_dir.resolve(); rd=a.run_dir.resolve()
 dm=json.loads((ds/'MANIFEST.json').read_text()); rm=json.loads((rd/'RUN.json').read_text())
 family=dm['heldout_family']; pred_manifest_path=rd/f'{family.upper()}_HELDOUT_PREDICTIONS.json'
 pred_manifest=json.loads(pred_manifest_path.read_text()); pred_path=rd/f'{family.upper()}_HELDOUT_PREDICTIONS.csv.gz'
 if rm.get('status')!='COMPLETE' or rm.get('heldout_family')!=family: raise RuntimeError('Training run is incomplete or family mismatch')
 if pred_manifest.get('status')!='COMPLETE' or pred_manifest.get('heldout_labels_loaded') is not False or pred_manifest.get('heldout_labels_accessed') is not False:
  raise RuntimeError('Predictions were not certified as label-blind before evaluation')
 if sha(pred_path)!=pred_manifest['prediction_sha256']: raise RuntimeError('Prediction file hash mismatch')
 if sha(a.source_data)!=dm['source_data_sha256']: raise RuntimeError('Evaluation source dataset does not match split provenance')
 if pred_manifest.get('metadata_sha256')!=dm['heldout_metadata_sha256']: raise RuntimeError('Prediction metadata provenance mismatch')
 # This is the first stage that loads affinity labels for the held-out family.
 labels=pd.read_csv(a.source_data,usecols=['pair_id','p_affinity_median','endpoint'])
 preds=pd.read_csv(pred_path,low_memory=False)
 if labels.pair_id.duplicated().any() or preds.pair_id.duplicated().any(): raise RuntimeError('Duplicate pair IDs')
 joined=preds.merge(labels,on='pair_id',how='left',validate='one_to_one',suffixes=('','_label'))
 if len(joined)!=len(preds) or joined.p_affinity_median.isna().any(): raise RuntimeError('Prediction/label pair coverage mismatch')
 if not np.array_equal(joined.endpoint.to_numpy(),joined.endpoint_label.to_numpy()): raise RuntimeError('Endpoint mismatch between predictions and labels')
 if not joined.curated_family.eq(family).all(): raise RuntimeError('Held-out family metadata mismatch')
 groups=joined.sequence_sha256.astype(str).to_numpy(); y=joined.p_affinity_median.to_numpy(dtype=np.float64)
 results=[]
 for rep in rm['completed_reps']:
  for endpoint in ('Kd','Ki'):
   mask=joined.endpoint.to_numpy()==endpoint
   if mask.sum()<2: continue
   ens=joined[f'pred_{rep}_ensemble'].to_numpy(dtype=np.float64)
   results.append({'representation':rep,'seed':'ensemble_mean','endpoint':endpoint,**metrics(y[mask],ens[mask],groups[mask])})
   for seed in rm['completed_seeds']:
    pred=joined[f'pred_{rep}_{seed}'].to_numpy(dtype=np.float64)
    results.append({'representation':rep,'seed':int(seed),'endpoint':endpoint,**metrics(y[mask],pred[mask],groups[mask])})
 out={'status':'COMPLETE','protocol':'one-time family-held-out evaluation; predictions and their hash frozen before held-out affinity labels were loaded',
  'heldout_family':family,'source_data_sha256':sha(a.source_data),'prediction_sha256':sha(pred_path),
  'training_data_sha256':rm['data_sha256'],'split_sha256':rm['split_sha256'],'rows':int(len(joined)),
  'heldout_labels_loaded_after_prediction_freeze':True,'results':results}
 dest=rd/f'{family.upper()}_HELDOUT_EVALUATION.json'; dest.write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
 table=pd.DataFrame([r for r in results if r['seed']=='ensemble_mean'])
 print(table[['representation','endpoint','n','pooled_rmse','pooled_mae','target_macro_rmse','pearson','spearman','concordance_index']].to_string(index=False))
 print('WROTE',dest,'records',len(results),flush=True)
if __name__=='__main__': main()

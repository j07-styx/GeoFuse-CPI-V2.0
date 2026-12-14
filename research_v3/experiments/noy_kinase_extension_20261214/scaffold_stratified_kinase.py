from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
base=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\runs_noy_multiview_attention_20261213\screen\lofo_kinase')
split=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\lofo_kinase_development_only_NOY.npz')
data=Path(r'E:\research work\GeoFuse-CPI-V2.0-audit\experiments\family_generalization_20261128\BINDINGDB_HUMAN_KDKI_PAIR_AGGREGATES_CONSTRUCT_SPECIFIC_V2.csv.gz')
z=np.load(split,allow_pickle=False); train=set(z['train_pair_id'].astype(str).tolist())
sc=np.load(base/'DEVELOPMENT_SCORING_LOCAL.npz',allow_pickle=False); pr=np.load(base/'PREDICTIONS_NOY.npz',allow_pickle=False)
assert np.array_equal(sc['pair_id'],pr['pair_id'])
fr=json.loads((base/'FREEZE.json').read_text()); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(base/'PREDICTIONS_NOY.npz')==fr['prediction_sha256']
assert sha(Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\TRAINING_INPUT_LOCK_RANKING_PILOT_V2.json'))==fr['input_lock_sha256']
meta=pd.read_csv(data,usecols=['pair_id','scaffold_key'],low_memory=False)
train_scaf=set(meta.loc[meta.pair_id.astype(str).isin(train),'scaffold_key'].astype(str))
test_scaf=meta.set_index(meta.pair_id.astype(str)).loc[sc['pair_id'].astype(str),'scaffold_key'].astype(str).to_numpy()
shared=np.isin(test_scaf,list(train_scaf)); y=sc['y']; ep=sc['endpoint']; target=sc['target']
pred={a:np.mean(np.stack([pr[a+'_'+str(s)] for s in [11,22,33,44,55]]),axis=0) for a in ['pair_mse','pair_rank','multiview_attention','chem_kernel']}
res={'status':'SCAFFOLD_STRATIFIED_HELD_FAMILY_AUDIT','freeze_verified':True,'scaffold_shared_pairs':int(shared.sum()),'scaffold_novel_pairs':int((~shared).sum()),'strata':{}}
for name,mask in [('shared_with_train',shared),('not_shared_with_train',~shared)]:
 res['strata'][name]={}
 for e,label in [(0,'Kd'),(1,'Ki')]:
  ix=np.flatnonzero(mask&(ep==e)); tids=np.unique(target[ix]); row={'pairs':int(len(ix)),'targets':int(len(tids))}
  for a,p in pred.items(): row[a+'_target_macro_RMSE']=float(np.mean([np.sqrt(np.mean((p[ix[target[ix]==t]]-y[ix[target[ix]==t]])**2)) for t in tids])) if len(tids) else None
  res['strata'][name][label]=row
(base/'KINASE_SCAFFOLD_STRATIFIED_HELDOUT.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n');print(json.dumps(res,indent=2))

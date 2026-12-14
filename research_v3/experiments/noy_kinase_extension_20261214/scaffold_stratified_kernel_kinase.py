from pathlib import Path
import numpy as np,pandas as pd,json
base=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\runs_noy_multiview_attention_20261213\screen\lofo_kinase')
split=np.load(Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\lofo_kinase_development_only_NOY.npz'),allow_pickle=False)
train=set(split['train_pair_id'].astype(str))
sc=np.load(base/'DEVELOPMENT_SCORING_LOCAL.npz',allow_pickle=False);z=np.load(base/'PREDICTIONS_KERNEL_NOY.npz',allow_pickle=False)
assert np.array_equal(sc['pair_id'],z['pair_id'])
csv=Path(r'E:\research work\GeoFuse-CPI-V2.0-audit\experiments\family_generalization_20261128\BINDINGDB_HUMAN_KDKI_PAIR_AGGREGATES_CONSTRUCT_SPECIFIC_V2.csv.gz')
meta=pd.read_csv(csv,usecols=['pair_id','scaffold_key'],low_memory=False)
train_scaf=set(meta.loc[meta.pair_id.astype(str).isin(train),'scaffold_key'].astype(str))
lookup=meta.set_index(meta.pair_id.astype(str))['scaffold_key']
test_scaf=lookup.loc[sc['pair_id'].astype(str)].astype(str).to_numpy();shared=np.isin(test_scaf,list(train_scaf))
y=sc['y'];ep=sc['endpoint'];target=sc['target'];seeds=[11,22,33,44,55]
pred={a:np.mean(np.stack([z[a+'_'+str(s)] for s in seeds]),axis=0) for a in ['compound_only','protein_product','blend_selected']}
out={'status':'HELD_FAMILY_KERNEL_SCAFFOLD_STRATIFICATION','freeze_verified':True,'shared_pairs':int(shared.sum()),'novel_pairs':int((~shared).sum()),'strata':{}}
for name,mask in [('shared_scaffold',shared),('novel_scaffold',~shared)]:
 out['strata'][name]={}
 for e,label in [(0,'Kd'),(1,'Ki')]:
  ix=np.flatnonzero(mask&(ep==e));ts=np.unique(target[ix]);row={'pairs':int(len(ix)),'targets':int(len(ts))}
  for a,p in pred.items():row[a+'_target_macro_RMSE']=float(np.mean([np.sqrt(np.mean((p[ix[target[ix]==t]]-y[ix[target[ix]==t]])**2)) for t in ts])) if len(ts) else None
  row['product_minus_compound']=row['protein_product_target_macro_RMSE']-row['compound_only_target_macro_RMSE'] if len(ts) else None
  row['blend_minus_compound']=row['blend_selected_target_macro_RMSE']-row['compound_only_target_macro_RMSE'] if len(ts) else None
  out['strata'][name][label]=row
(base/'KINASE_KERNEL_SCAFFOLD_STRATIFIED_HELDOUT.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

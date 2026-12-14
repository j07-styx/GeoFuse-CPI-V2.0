from pathlib import Path
import numpy as np,json
base=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\runs_noy_multiview_attention_20261213\screen\lofo_kinase')
sc=np.load(base/'DEVELOPMENT_SCORING_LOCAL.npz',allow_pickle=False);z=np.load(base/'PREDICTIONS_KERNEL_NOY.npz',allow_pickle=False)
assert np.array_equal(sc['pair_id'],z['pair_id'])
y=sc['y'];ep=sc['endpoint'];target=sc['target'];seeds=[11,22,33,44,55]
pred={a:np.mean(np.stack([z[a+'_'+str(s)] for s in seeds]),axis=0) for a in ['compound_only','protein_product','blend_selected']}
out={'status':'HELD_FAMILY_TARGET_LEVEL_KERNEL_DECOMPOSITION','split':'lofo_kinase','min_pairs_per_target':5,'endpoints':{}}
for e,label in [(0,'Kd'),(1,'Ki')]:
 pos=np.flatnonzero(ep==e);rows=[]
 for t in np.unique(target[pos]):
  q=pos[target[pos]==t]
  if len(q)<1:continue
  r={'target':str(t),'n_pairs':int(len(q))}
  for a,p in pred.items():r[a+'_RMSE']=float(np.sqrt(np.mean((p[q]-y[q])**2)))
  r['product_minus_compound']=r['protein_product_RMSE']-r['compound_only_RMSE']
  r['blend_minus_compound']=r['blend_selected_RMSE']-r['compound_only_RMSE']
  rows.append(r)
 deltas=np.array([x['product_minus_compound'] for x in rows])
 out['endpoints'][label]={'targets':len(rows),'target_rows':rows,'summary':{'targets_product_better':int((deltas<0).sum()),'targets_compound_better':int((deltas>0).sum()),'median_delta':float(np.median(deltas)),'mean_delta':float(deltas.mean()),'best_10_mean_delta':float(np.mean(np.sort(deltas)[:10])),'worst_10_mean_delta':float(np.mean(np.sort(deltas)[-10:]))}}
(base/'KINASE_TARGET_LEVEL_KERNEL_EFFECTS.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v['summary'] for k,v in out['endpoints'].items()},indent=2))

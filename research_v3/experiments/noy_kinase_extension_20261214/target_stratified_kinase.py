from pathlib import Path
import numpy as np,json,statistics
base=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\runs_noy_multiview_attention_20261213\screen\lofo_kinase')
sc=np.load(base/'DEVELOPMENT_SCORING_LOCAL.npz',allow_pickle=False); pr=np.load(base/'PREDICTIONS_NOY.npz',allow_pickle=False)
print('PREDICTION_KEYS',pr.files)
y=sc['y']; ep=sc['endpoint']; target=sc['target'];
arms=['pair_mse','pair_rank','multiview_attention','chem_kernel']
pred={a:np.mean(np.stack([pr[a+'_'+str(s)] for s in [11,22,33,44,55]]),axis=0) for a in arms}
pred['frozen_v2_reference']=pr['frozen_v2_reference']
out={'status':'TARGET_STRATIFIED_DESCRIPTIVE_AUDIT','seed_aggregation':'mean of five frozen seed predictions; descriptive only','endpoints':{}}
for e,label in [(0,'Kd'),(1,'Ki')]:
 ix=np.flatnonzero(ep==e); rows=[]
 for t in np.unique(target[ix]):
  q=ix[target[ix]==t]
  if len(q)<5: continue
  d={'target':str(t),'n_pairs':int(len(q))}
  for a,p in pred.items(): d[a+'_rmse']=float(np.sqrt(np.mean((p[q]-y[q])**2)))
  d['kernel_minus_pairmse']=d['chem_kernel_rmse']-d['pair_mse_rmse']
  d['kernel_minus_v2']=d['chem_kernel_rmse']-d['frozen_v2_reference_rmse']
  rows.append(d)
 out['endpoints'][label]={'n_pairs':int(len(ix)),'n_targets_ge5':len(rows),'target_rows':rows}
 for a in arms+['frozen_v2_reference']:
  vals=[r[a+'_rmse'] for r in rows]
  out['endpoints'][label].setdefault('summary',{})[a]={'median_target_RMSE':float(np.median(vals)),'mean_target_RMSE':float(np.mean(vals))}
  out['endpoints'][label]['summary'][a]['targets_best'] = sum(r[a+'_rmse']==min(r[k+'_rmse'] for k in pred) for r in rows)
 (base/'KINASE_TARGET_STRATIFIED_AUDIT.json').write_text(json.dumps(out,indent=2)+'\n')
 print(label,{a:out['endpoints'][label]['summary'][a] for a in pred})
fr=json.loads((base/'FREEZE.json').read_text()); n=fr['test_count']; overlap=fr['scaffold_overlap']['test']['pairs_with_train_scaffold']
scaf={'test_pairs':n,'pairs_sharing_train_scaffold':overlap,'fraction':overlap/n,'pairs_without_train_scaffold':n-overlap,'fraction_without_train_scaffold':1-overlap/n,'interpretation':'Held-family protein split is not fully chemical-scaffold-disjoint.'}
(base/'KINASE_SCAFFOLD_OVERLAP_AUDIT.json').write_text(json.dumps(scaf,indent=2)+'\n');print('SCAFFOLD',scaf)

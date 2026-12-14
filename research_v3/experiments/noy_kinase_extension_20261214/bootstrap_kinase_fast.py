from pathlib import Path
import numpy as np,json
base=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\runs_noy_multiview_attention_20261213\screen\lofo_kinase')
sc=np.load(base/'DEVELOPMENT_SCORING_LOCAL.npz',allow_pickle=False); pr=np.load(base/'PREDICTIONS_NOY.npz',allow_pickle=False)
assert np.array_equal(sc['pair_id'],pr['pair_id'])
y=sc['y']; ep=sc['endpoint']; target=sc['target']; cluster=sc['cluster']; seeds=[11,22,33,44,55]
pred={k:pr[k].astype(float) for k in pr.files if k!='pair_id'}
rng=np.random.default_rng(20261214); out={'status':'PAIRED_HOMOLOGY_CLUSTER_BOOTSTRAP','replicates':3000,'resampling_unit':'homology clusters sampled with replacement within endpoint; paired across all models and seeds','endpoints':{}}
for e,label in [(0,'Kd'),(1,'Ki')]:
 ix=np.flatnonzero(ep==e); ts=np.unique(target[ix]); gs=np.unique(cluster[ix]);
 # Build target x cluster x model x seed sufficient-statistic tensors.
 keys=[]
 for arm in ['pair_mse','pair_rank','multiview_attention','chem_kernel']:
  for s in seeds: keys.append((arm+'_'+str(s),arm,s))
 keys.append(('frozen_v2_reference','frozen_v2_reference',None))
 sums=np.zeros((len(ts),len(gs),len(keys)),dtype=np.float64); counts=np.zeros((len(ts),len(gs)),dtype=np.float64)
 ti={v:i for i,v in enumerate(ts)}; gi={v:i for i,v in enumerate(gs)}
 for row in ix:
  a=ti[target[row]]; b=gi[cluster[row]]; counts[a,b]+=1
  for j,(key,arm,s) in enumerate(keys): sums[a,b,j]+=(pred[key][row]-y[row])**2
 # bootstrap cluster multiplicities; same draws for all model arms
 boot={k:[] for k in ['pair_rank_vs_pair_mse','multiview_vs_pair_mse','pair_mse_vs_chem_kernel','pair_mse_vs_v2']}
 for b in range(3000):
  draw=rng.integers(0,len(gs),size=len(gs)); mult=np.bincount(draw,minlength=len(gs))
  c=counts@mult; valid=c>0; den=c[valid]
  mse=np.einsum('tgm,g->tm',sums,mult)[valid,:]/den[:,None]; score=np.sqrt(mse).mean(axis=0)
  ixkey={k:i for i,(k,_,_) in enumerate(keys)}
  for name,left,right in [('pair_rank_vs_pair_mse','pair_rank','pair_mse'),('multiview_vs_pair_mse','multiview_attention','pair_mse'),('pair_mse_vs_chem_kernel','pair_mse','chem_kernel'),('pair_mse_vs_v2','pair_mse','frozen_v2_reference')]:
   dd=[]
   for s in seeds:
    li=ixkey[left+'_'+str(s)] if left!='frozen_v2_reference' else ixkey[left]
    ri=ixkey[right+'_'+str(s)] if right!='frozen_v2_reference' else ixkey[right]
    dd.append(score[li]-score[ri])
   boot[name].append(float(np.mean(dd)))
 def ci(v): return [float(np.quantile(v,.025)),float(np.quantile(v,.975))]
 out['endpoints'][label]={'n_pairs':int(len(ix)),'n_homology_clusters':int(len(gs)),'paired_mean_delta_target_macro_RMSE':{k:{'mean':float(np.mean(v)),'ci95':ci(v),'probability_delta_below_zero':float(np.mean(np.asarray(v)<0))} for k,v in boot.items()}}
(base/'KINASE_CLUSTER_BOOTSTRAP_3000.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

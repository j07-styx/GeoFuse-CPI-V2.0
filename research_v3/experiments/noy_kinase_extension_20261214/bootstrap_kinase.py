from pathlib import Path
import numpy as np,json
base=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\runs_noy_multiview_attention_20261213\screen\lofo_kinase')
sc=np.load(base/'DEVELOPMENT_SCORING_LOCAL.npz',allow_pickle=False); pr=np.load(base/'PREDICTIONS_NOY.npz',allow_pickle=False)
assert np.array_equal(sc['pair_id'],pr['pair_id'])
y=sc['y']; ep=sc['endpoint']; target=sc['target']; cluster=sc['cluster']; seeds=[11,22,33,44,55]
pred={k:pr[k].astype(float) for k in pr.files if k!='pair_id'}
rng=np.random.default_rng(20261214); result={'status':'PAIRED_HOMOLOGY_CLUSTER_BOOTSTRAP','replicates':3000,'resampling_unit':'homology clusters sampled with replacement within endpoint; same sampled rows for every model and seed','endpoints':{}}
for e,label in [(0,'Kd'),(1,'Ki')]:
 ix=np.flatnonzero(ep==e); groups=np.unique(cluster[ix]); by={g:ix[cluster[ix]==g] for g in groups}
 comparisons={'pair_rank_vs_pair_mse':lambda s: (pred['pair_rank_'+str(s)],pred['pair_mse_'+str(s)]),'multiview_vs_pair_mse':lambda s:(pred['multiview_attention_'+str(s)],pred['pair_mse_'+str(s)]),'pair_mse_vs_chem_kernel':lambda s:(pred['pair_mse_'+str(s)],pred['chem_kernel_'+str(s)]),'pair_mse_vs_v2':lambda s:(pred['pair_mse_'+str(s)],pred['frozen_v2_reference'])}
 diffs={k:[] for k in comparisons}
 for b in range(3000):
  sampled=rng.choice(groups,size=len(groups),replace=True); rows=np.concatenate([by[g] for g in sampled]); tids=np.unique(target[rows])
  for name,fn in comparisons.items():
   seed_d=[]
   for s in seeds:
    a,c=fn(s)
    ra=np.mean([np.sqrt(np.mean((a[rows[target[rows]==t]]-y[rows[target[rows]==t]])**2)) for t in tids if np.any(target[rows]==t)])
    rc=np.mean([np.sqrt(np.mean((c[rows[target[rows]==t]]-y[rows[target[rows]==t]])**2)) for t in tids if np.any(target[rows]==t)])
    seed_d.append(ra-rc)
   diffs[name].append(float(np.mean(seed_d)))
 def ci(v): return [float(np.quantile(v,.025)),float(np.quantile(v,.975))]
 result['endpoints'][label]={'n_pairs':len(ix),'n_homology_clusters':len(groups),'mean_paired_delta_target_macro_RMSE':{k:{'mean':float(np.mean(v)),'ci95':ci(v),'bootstrap_probability_delta_below_zero':float(np.mean(np.asarray(v)<0))} for k,v in diffs.items()}}
(base/'KINASE_CLUSTER_BOOTSTRAP_3000.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

from pathlib import Path
import numpy as np,json
base=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\runs_noy_multiview_attention_20261213\screen\lofo_kinase')
sc=np.load(base/'DEVELOPMENT_SCORING_LOCAL.npz',allow_pickle=False);z=np.load(base/'PREDICTIONS_KERNEL_NOY.npz',allow_pickle=False)
assert np.array_equal(sc['pair_id'],z['pair_id'])
y=sc['y'];ep=sc['endpoint'];target=sc['target'];cluster=sc['cluster'];seeds=[11,22,33,44,55]
arms=['compound_only','protein_product','blend_selected'];pred={a:np.mean(np.stack([z[a+'_'+str(s)] for s in seeds]),axis=0) for a in arms}
rng=np.random.default_rng(20261216);out={'status':'TARGET_THEN_HOMOLOGY_CLUSTER_PAIRED_BOOTSTRAP','replicates':5000,'resampling':'targets with replacement, then homology clusters with replacement within each sampled target; paired rows for all arms','endpoints':{}}
for e,label in [(0,'Kd'),(1,'Ki')]:
 pos=np.flatnonzero(ep==e);ts=np.unique(target[pos]);by={}
 for t in ts:
  q=pos[target[pos]==t];gs=np.unique(cluster[q]);by[t]=[q[cluster[q]==g] for g in gs]
 vals={a:[] for a in arms}
 for b in range(5000):
  sampled=rng.choice(ts,size=len(ts),replace=True);scores={a:[] for a in arms}
  for t in sampled:
   cl=by[t];draw=rng.integers(0,len(cl),size=len(cl));rows=np.concatenate([cl[j] for j in draw])
   for a in arms:scores[a].append(float(np.sqrt(np.mean((pred[a][rows]-y[rows])**2))))
  for a in arms:vals[a].append(float(np.mean(scores[a])))
 def ci(x):return [float(np.quantile(x,.025)),float(np.quantile(x,.975))]
 comp=np.asarray(vals['compound_only']);entry={'n_pairs':int(len(pos)),'n_targets':int(len(ts)),'n_clusters':int(len(np.unique(cluster[pos]))),'observed_target_macro_RMSE':{a:float(np.mean([np.sqrt(np.mean((pred[a][pos[target[pos]==t]]-y[pos[target[pos]==t]])**2)) for t in ts])) for a in arms},'paired_delta_vs_compound_only':{}}
 for a in ['protein_product','blend_selected']:
  delta=np.asarray(vals[a])-comp;entry['paired_delta_vs_compound_only'][a]={'bootstrap_mean_delta':float(delta.mean()),'ci95':ci(delta),'probability_delta_below_zero':float(np.mean(delta<0))}
 out['endpoints'][label]=entry
(base/'KINASE_TARGET_CLUSTER_BOOTSTRAP_5000.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

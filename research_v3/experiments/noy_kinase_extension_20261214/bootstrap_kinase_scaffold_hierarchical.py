from pathlib import Path
import numpy as np,pandas as pd,json
base=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\runs_noy_multiview_attention_20261213\screen\lofo_kinase')
split=np.load(Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\lofo_kinase_development_only_NOY.npz'),allow_pickle=False)
train=set(split['train_pair_id'].astype(str))
sc=np.load(base/'DEVELOPMENT_SCORING_LOCAL.npz',allow_pickle=False);z=np.load(base/'PREDICTIONS_KERNEL_NOY.npz',allow_pickle=False)
csv=Path(r'E:\research work\GeoFuse-CPI-V2.0-audit\experiments\family_generalization_20261128\BINDINGDB_HUMAN_KDKI_PAIR_AGGREGATES_CONSTRUCT_SPECIFIC_V2.csv.gz')
meta=pd.read_csv(csv,usecols=['pair_id','scaffold_key'],low_memory=False);train_scaf=set(meta.loc[meta.pair_id.astype(str).isin(train),'scaffold_key'].astype(str))
lookup=meta.set_index(meta.pair_id.astype(str))['scaffold_key'];shared=np.isin(lookup.loc[sc['pair_id'].astype(str)].astype(str).to_numpy(),list(train_scaf))
y=sc['y'];ep=sc['endpoint'];target=sc['target'];cluster=sc['cluster'];seeds=[11,22,33,44,55]
pred={a:np.mean(np.stack([z[a+'_'+str(s)] for s in seeds]),axis=0) for a in ['compound_only','protein_product','blend_selected']}
rng=np.random.default_rng(20261217);out={'status':'SCAFFOLD_STRATIFIED_TARGET_CLUSTER_BOOTSTRAP','replicates':3000,'resampling':'targets with replacement then homology clusters within target; paired across models','endpoints':{}}
for name,sm in [('shared_scaffold',shared),('novel_scaffold',~shared)]:
 out['endpoints'][name]={}
 for e,label in [(0,'Kd'),(1,'Ki')]:
  pos=np.flatnonzero(sm&(ep==e));ts=np.unique(target[pos]);by={}
  for t in ts:
   q=pos[target[pos]==t];gs=np.unique(cluster[q]);by[t]=[q[cluster[q]==g] for g in gs]
  vals={a:[] for a in pred}
  for b in range(3000):
   sampled=rng.choice(ts,size=len(ts),replace=True);scores={a:[] for a in pred}
   for t in sampled:
    cl=by[t];draw=rng.integers(0,len(cl),size=len(cl));rows=np.concatenate([cl[j] for j in draw])
    for a in pred:scores[a].append(float(np.sqrt(np.mean((pred[a][rows]-y[rows])**2))))
   for a in pred:vals[a].append(float(np.mean(scores[a])))
  comp=np.asarray(vals['compound_only']);entry={'pairs':int(len(pos)),'targets':int(len(ts)),'clusters':int(len(np.unique(cluster[pos]))),'observed_target_macro_RMSE':{a:float(np.mean([np.sqrt(np.mean((pred[a][pos[target[pos]==t]]-y[pos[target[pos]==t]])**2)) for t in ts])) for a in pred},'paired_delta_vs_compound_only':{}}
  for a in ['protein_product','blend_selected']:
   delta=np.asarray(vals[a])-comp;entry['paired_delta_vs_compound_only'][a]={'mean_delta':float(delta.mean()),'ci95':[float(np.quantile(delta,.025)),float(np.quantile(delta,.975))],'probability_delta_below_zero':float(np.mean(delta<0))}
  out['endpoints'][name][label]=entry
(base/'KINASE_SCAFFOLD_TARGET_CLUSTER_BOOTSTRAP_3000.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

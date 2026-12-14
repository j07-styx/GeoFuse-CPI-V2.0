from pathlib import Path
import importlib.util,numpy as np,json,hashlib
out=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214')
spec=importlib.util.spec_from_file_location('geo_runner',out/'run_noy_multiview_attention.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.source_lock();d=m.Data('lofo_kinase','cuda');te=d.roles['test']
base=out/'runs_noy_multiview_attention_20261213'/'screen'/'lofo_kinase';freeze=json.loads((base/'FREEZE_KERNEL.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert freeze['status']=='PREDICTIONS_FROZEN_UNSCORED' and freeze['test_labels_loaded'] is False
assert sha(base/'PREDICTIONS_KERNEL_NOY.npz')==freeze['prediction_sha256']
assert sha(out/'TRAINING_INPUT_LOCK_RANKING_PILOT_V2.json')==freeze['input_lock_sha256']
with np.load(base/'PREDICTIONS_KERNEL_NOY.npz',allow_pickle=False) as z:
 assert np.array_equal(z['pair_id'],d.ids[te]);pred={k:z[k].astype(np.float32) for k in z.files if k!='pair_id'}
assert all(np.isfinite(v).all() for v in pred.values())
# No held-family labels have been read before the checks above.
d.load_labels(te,freeze_verified=True)
arms=['compound_only','protein_product','blend_selected'];seeds=m.SEEDS
report={'status':'HELD_FAMILY_KERNEL_EVALUATION_COMPLETE','split':'lofo_kinase','seeds':seeds,'freeze_sha256':sha(base/'FREEZE_KERNEL.json'),'prediction_sha256':sha(base/'PREDICTIONS_KERNEL_NOY.npz'),'input_lock_sha256':freeze['input_lock_sha256'],'test_labels_loaded_after_verified_freeze':True,'endpoints':{}}
rng=np.random.default_rng(20261215)
for e,label in [(0,'Kd'),(1,'Ki')]:
 pos=np.flatnonzero(d.endpoint[te]==e);ix=te[pos];y=d.y[ix];target=d.target[ix];cluster=d.group[ix]
 entry={'n_pairs':int(len(ix)),'n_targets':int(len(np.unique(target))),'n_homology_clusters':int(len(np.unique(cluster))),'models':{}}
 ens={a:np.mean(np.stack([pred[a+'_'+str(s)][pos] for s in seeds]),axis=0) for a in arms}
 for a in arms:
  vals=[]
  for s in seeds:
   q=pred[a+'_'+str(s)][pos];vals.append(m.metric(d,ix,q))
  entry['models'][a]={'per_seed':vals,'ensemble':m.metric(d,ix,ens[a])}
 groups=np.unique(cluster);by={g:np.flatnonzero(cluster==g) for g in groups}
 boot={a:[] for a in arms}
 for b in range(3000):
  draw=rng.choice(groups,size=len(groups),replace=True);rows=np.concatenate([by[g] for g in draw]);
  for a in arms:boot[a].append(m.target_macro(y[rows],ens[a][rows],target[rows]))
 entry['paired_cluster_bootstrap_3000']={}
 for a in ['protein_product','blend_selected']:
  delta=np.asarray(boot[a])-np.asarray(boot['compound_only'])
  entry['paired_cluster_bootstrap_3000'][a+'_minus_compound_only']={'mean_delta':float(delta.mean()),'ci95':[float(np.quantile(delta,.025)),float(np.quantile(delta,.975))],'probability_delta_below_zero':float(np.mean(delta<0))}
 report['endpoints'][label]=entry
(base/'EVALUATION_KERNEL_HELDOUT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report,indent=2))

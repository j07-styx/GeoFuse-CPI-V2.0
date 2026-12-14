from pathlib import Path
import importlib.util,numpy as np,json
out=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214')
spec=importlib.util.spec_from_file_location('geo_runner',out/'run_noy_multiview_attention.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.source_lock();d=m.Data('lofo_kinase','cuda')
base=out/'runs_noy_multiview_attention_20261213'/'screen'/'lofo_kinase';sc=np.load(base/'DEVELOPMENT_SCORING_LOCAL.npz',allow_pickle=False)
res={'status':'KINASE_ENDPOINT_DISTRIBUTION_AUDIT','split':'lofo_kinase','endpoints':{}}
for e,label in [(0,'Kd'),(1,'Ki')]:
 entry={}
 for role in ['train','val']:
  ix=d.roles[role];ix=ix[d.endpoint[ix]==e];y=d.y[ix]
  entry[role]={'pairs':len(ix),'targets':len(np.unique(d.target[ix])),'clusters':len(np.unique(d.group[ix])),'mean':float(y.mean()),'sd':float(y.std()),'q05':float(np.quantile(y,.05)),'q50':float(np.quantile(y,.5)),'q95':float(np.quantile(y,.95))}
 ix=np.flatnonzero(sc['endpoint']==e);y=sc['y'][ix]
 entry['test']={'pairs':len(ix),'targets':len(np.unique(sc['target'][ix])),'clusters':len(np.unique(sc['cluster'][ix])),'mean':float(y.mean()),'sd':float(y.std()),'q05':float(np.quantile(y,.05)),'q50':float(np.quantile(y,.5)),'q95':float(np.quantile(y,.95))}
 res['endpoints'][label]=entry
pred=json.loads((base/'EVALUATION_KERNEL_HELDOUT.json').read_text())
for ep in ['Kd','Ki']:
 for a in ['compound_only','protein_product']:
  x=pred['endpoints'][ep]['models'][a]['ensemble'];res['endpoints'][ep].setdefault('prediction_diagnostics',{})[a]={k:x[k] for k in ['mean_error','SD_ratio','RMSE','MAE','target_macro_RMSE']}
(base/'KINASE_ENDPOINT_DISTRIBUTION_AUDIT.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))

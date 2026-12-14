from pathlib import Path
import importlib.util,numpy as np,json,torch
from scipy.stats import spearmanr,pearsonr
out=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214')
spec=importlib.util.spec_from_file_location('geo_runner',out/'run_noy_multiview_attention.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.source_lock();d=m.Data('lofo_kinase','cuda');tr=d.roles['train'];te=d.roles['test']
base=out/'runs_noy_multiview_attention_20261213'/'screen'/'lofo_kinase'
sc=np.load(base/'DEVELOPMENT_SCORING_LOCAL.npz',allow_pickle=False);assert np.array_equal(sc['pair_id'],d.ids[te])
effects=json.loads((base/'KINASE_TARGET_LEVEL_KERNEL_EFFECTS.json').read_text());summaries={}
train_p=torch.as_tensor(np.unique(d.pidx[tr]),device=d.device);test_targets=sc['target'];test_pidx=d.pidx[te]
for ep in ['Kd','Ki']:
 effect_map={r['target']:r for r in effects['endpoints'][ep]['target_rows']};vals=[];missing=[]
 pos=np.flatnonzero(sc['endpoint']==(0 if ep=='Kd' else 1))
 for t in np.unique(test_targets[pos]):
  local=pos[test_targets[pos]==t];pidx=torch.as_tensor(np.unique(test_pidx[local]),device=d.device)
  sim=(d.p[pidx]@d.p[train_p].T)/1280.;mx=float(sim.max().item())
  row=effect_map.get(str(t))
  if row is None:missing.append(str(t));continue
  vals.append({'target':str(t),'max_train_ESM2_cosine':mx,'product_minus_compound_RMSE':row['product_minus_compound']})
 x=np.array([r['max_train_ESM2_cosine'] for r in vals]);y=np.array([r['product_minus_compound_RMSE'] for r in vals])
 q=np.quantile(x,[.25,.5,.75]);bins=np.digitize(x,q)
 summ={'n_targets':len(x),'unmatched_targets':missing,'spearman_r':float(spearmanr(x,y).statistic),'pearson_r':float(pearsonr(x,y).statistic),'quartiles':[]}
 for b in range(4):
  z=y[bins==b];summ['quartiles'].append({'quartile':b+1,'n':len(z),'median_max_train_similarity':float(np.median(x[bins==b])),'mean_delta_product_minus_compound':float(z.mean()),'targets_improved':int((z<0).sum())})
 summaries[ep]={'summary':summ,'targets':vals};print(ep,summ,flush=True)
report={'status':'DESCRIPTIVE_TARGET_LEVEL_SEQUENCE_SIMILARITY_AUDIT','similarity':'maximum ESM2 cosine to any training target sequence','effect':'per-target held-family RMSE difference; negative favors protein conditioning','endpoints':summaries}
(base/'KINASE_ESM_SIMILARITY_EFFECT_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n');print('SAVED')

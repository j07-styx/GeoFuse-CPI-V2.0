from pathlib import Path
import json,statistics
p=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\runs_noy_multiview_attention_20261213\screen\lofo_kinase\EVALUATION_HELDOUT.json')
r=json.loads(p.read_text()); m=r['metrics']; seeds=r['seeds']
arms=['pair_mse','pair_rank','multiview_attention','chem_kernel','frozen_v2_reference']
out={'status':'KINASE_FIVE_SEED_AGGREGATE','seeds':seeds,'split':r['split'],'freeze_sha256':r['freeze_sha256'],'prediction_sha256':r['prediction_sha256'],'scoring_sha256':r['scoring_sha256'],'families':{},'paired_vs_pair_mse':{}}
for arm in arms:
 for ep in ['Kd','Ki']:
  out['families'].setdefault(arm,{})
  out['families'][arm][ep]={}
  for met in ['target_macro_RMSE','RMSE','MAE','Pearson','Spearman','C_index','within_sequence_macro_Spearman']:
   vals=[]
   ks=['frozen_v2_reference'] if arm=='frozen_v2_reference' else [arm+'_'+str(s) for s in seeds]
   for k in ks:
    v=m[k][ep].get(met)
    if v is not None: vals.append(float(v))
   if vals: out['families'][arm][ep][met]={'mean':statistics.mean(vals),'sd':statistics.stdev(vals) if len(vals)>1 else None,'values':vals}
for arm in ['pair_rank','multiview_attention']:
 out['paired_vs_pair_mse'][arm]={}
 for ep in ['Kd','Ki']:
  d=[m[arm+'_'+str(s)][ep]['target_macro_RMSE']-m['pair_mse_'+str(s)][ep]['target_macro_RMSE'] for s in seeds]
  out['paired_vs_pair_mse'][arm][ep]={'mean_delta':statistics.mean(d),'sd_delta':statistics.stdev(d),'wins_lower_rmse':sum(x<0 for x in d),'seed_deltas':d}
dest=p.parent/'KINASE_FIVE_SEED_AGGREGATE.json';dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print(json.dumps(out,indent=2));print('SAVED',dest)

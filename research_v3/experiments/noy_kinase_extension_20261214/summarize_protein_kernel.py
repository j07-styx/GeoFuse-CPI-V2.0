from pathlib import Path
import json
root=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\runs_noy_multiview_attention_20261213\screen')
files={'kinase':'lofo_kinase/PROTEIN_CONDITIONED_KERNEL_PAIR_ANCHOR_PSD_VALIDATION_PILOT.json','GPCR':'lofo_GPCR/GPCR_PROTEIN_CONDITIONED_KERNEL_PAIR_ANCHOR_PSD_VALIDATION_PILOT.json','protease':'lofo_protease/PROTEASE_KD_PROTEIN_CONDITIONED_KERNEL_PAIR_ANCHOR_PSD_VALIDATION_PILOT.json','ion_channel':'lofo_ion_channel/ION_CHANNEL_KD_PROTEIN_CONDITIONED_KERNEL_PAIR_ANCHOR_PSD_VALIDATION_PILOT.json'}
out={'status':'VALIDATION_ONLY_CROSS_FAMILY_SUMMARY','kernel':'50:50 Morgan/FCFP generalized Tanimoto multiplied by PSD shifted ESM2 cosine (1+cos)/2','anchors':'256 unique compound-protein pairs per seed','seeds':[11,22,33,44,55],'heldout_labels_accessed':False,'families':{}}
for fam,rel in files.items():
 p=root/rel
 if not p.exists(): out['families'][fam]={'status':'PENDING'}; continue
 r=json.loads(p.read_text()); row={}
 for ep,v in r['endpoints'].items():
  a=v['compound_only']; b=v['protein_conditioned']; d=[x-y for x,y in zip(b['per_seed'],a['per_seed'])]
  row[ep]={'compound_only_mean':a['validation_target_macro_RMSE_mean'],'protein_conditioned_mean':b['validation_target_macro_RMSE_mean'],'delta_conditioned_minus_compound':b['validation_target_macro_RMSE_mean']-a['validation_target_macro_RMSE_mean'],'relative_improvement_percent':100*(a['validation_target_macro_RMSE_mean']-b['validation_target_macro_RMSE_mean'])/a['validation_target_macro_RMSE_mean'],'seed_deltas':d,'seed_wins_conditioned':sum(x<0 for x in d),'anchor_seed_sd_compound':a['sd_across_anchor_seeds'],'anchor_seed_sd_conditioned':b['sd_across_anchor_seeds']}
 out['families'][fam]=row
dest=root/'PROTEIN_CONDITIONED_KERNEL_CROSS_FAMILY_SUMMARY.json'; dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); print(json.dumps(out,indent=2))

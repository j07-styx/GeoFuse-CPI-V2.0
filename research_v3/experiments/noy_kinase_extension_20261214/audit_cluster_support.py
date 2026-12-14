from pathlib import Path
import json
src=Path(r'E:\\research work\\GeoFuse-CPI-V3.0\\research_v3\\experiments\\noy_multiview_attention_20261213\\MANIFEST_NOY.json')
m=json.loads(src.read_text()); out={'status':'DESIGN_SUPPORT_AUDIT','families':{}}
for name,sp in m['splits'].items():
 roles={}
 for role in ['train_pair_id','val_pair_id','test_pair_id']:
  roles[role.replace('_pair_id','')]={}
  for ep in ['Kd','Ki']:
   q=sp['role_endpoint_counts'][role][ep]; n=q['homology_clusters']
   flag='LOW_CLUSTER_SUPPORT' if n<10 else ('LIMITED_CLUSTER_SUPPORT' if n<20 else 'ADEQUATE_FOR_DESCRIPTIVE_ANALYSIS')
   roles[role.replace('_pair_id','')][ep]={'pairs':q['pairs'],'homology_clusters':n,'family_count':q['family_count'],'support_flag':flag}
 out['families'][name]=roles
dest=Path(r'E:\\research work\\GeoFuse-CPI-V3.0\\research_v3\\experiments\\noy_kinase_extension_20261214\\FOUR_FAMILY_CLUSTER_SUPPORT_AUDIT.json')
dest.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))

#!/usr/bin/env python3
"""Generate label-free exploratory V2.0 Davis/Metz transfer predictions for OpenPLBind.
No OpenPLBind affinity values are read; output is not an external validation result."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--features',required=True);ap.add_argument('--checkpoint',required=True);ap.add_argument('--anchors',required=True);ap.add_argument('--inference-dir',required=True);ap.add_argument('--output',required=True)
 a=ap.parse_args();sys.path.insert(0,a.inference_dir)
 from geofuse_portable_kinase import Predictor
 z=np.load(a.features,allow_pickle=False)
 required={'pdb_id','sequence_embeddings','sequence_index','smiles','smiles_index','cluster_id','endpoint','assay_type','within_dataset_primary_candidate'}
 if not required.issubset(z.files):raise ValueError(f'Missing feature arrays: {required-set(z.files)}')
 ids=z['pdb_id'].astype(str);n=len(ids)
 assert n==727 and z['sequence_index'].shape==(n,) and z['smiles_index'].shape==(n,)
 embeddings=z['sequence_embeddings'][z['sequence_index']].astype(np.float32)
 smiles=z['smiles'][z['smiles_index']].astype(str).tolist()
 assert embeddings.shape==(n,1280) and np.isfinite(embeddings).all()
 assert len(smiles)==n and all(smiles)
 eligible=z['within_dataset_primary_candidate'].astype(bool)
 predictor=Predictor(a.checkpoint,a.anchors)
 predictions={}
 for assay in ('davis','metz'):
  if assay not in predictor.available_assays:raise ValueError(f'Frozen checkpoint lacks {assay} head')
  predictions[assay]=predictor.predict(assay,smiles,embeddings).astype(float)
  if not np.isfinite(predictions[assay]).all():raise ValueError(f'Non-finite {assay} predictions')
 predictor.a.close()
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('w',encoding='utf-8',newline='') as f:
  w=csv.writer(f,delimiter='\t');w.writerow(['pdb_id','endpoint','assay_type','within_dataset_primary_candidate','cluster_id','geofuse_v2_davis_pKd','geofuse_v2_metz_pKd'])
  for i in range(n):
   if eligible[i]:w.writerow([ids[i],str(z['endpoint'][i]),str(z['assay_type'][i]),'true',str(z['cluster_id'][i]),format(predictions['davis'][i],'.8g'),format(predictions['metz'][i],'.8g')])
 meta={'status':'LABEL_FREE_EXPLORATORY_TRANSFER_PREDICTIONS_COMPLETE_NOT_EXTERNAL_VALIDATION','rows_scored':int(eligible.sum()),'rows_available':n,'endpoint_counts_scored':{ep:int(((z['endpoint']==ep)&eligible).sum()) for ep in ('Kd','Ki')},'input_features_sha256':sha(a.features),'checkpoint_sha256':sha(a.checkpoint),'anchors_sha256':sha(a.anchors),'predictions_sha256':sha(out),'model':'Frozen GeoFuse-CPI V2.0 portable ESM2/Morgan predictor','heads':{'davis':'pKd','metz':'pKd'},'affinity_values_read':False,'model_selection_or_calibration_on_external_data':False,'interpretation':'Predictions are label-free exploratory transfer outputs from DAVIS- and METZ-trained heads. They are not calibrated Kd/Ki predictions and cannot establish external performance. Exact compound-target and homology overlap with original training data remains unaudited.'}
 out.with_suffix('.manifest.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(meta,indent=2))
if __name__=='__main__':main()

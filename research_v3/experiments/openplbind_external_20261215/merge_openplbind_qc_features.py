#!/usr/bin/env python3
"""Join label-free endpoint/cluster QC metadata onto prepared OpenPLBind features."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--features',required=True);ap.add_argument('--clusters',required=True);ap.add_argument('--endpoints',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 z=np.load(a.features,allow_pickle=False);c=read(a.clusters);e=read(a.endpoints)
 ids=z['pdb_id'].astype(str).tolist();
 if len(ids)!=727 or len(c)!=727 or len(e)!=727:raise SystemExit('Expected 727 rows in all inputs')
 cm={r['pdb_id']:r for r in c};em={r['pdb_id']:r for r in e}
 if set(ids)!=set(cm) or set(ids)!=set(em):raise SystemExit('PDB ID mismatch across feature and QC indexes')
 cluster=np.asarray([cm[x]['cluster_id'] for x in ids],dtype=str)
 endpoint=np.asarray([em[x]['endpoint'] for x in ids],dtype=str)
 assay=np.asarray([em[x]['assay_type'] for x in ids],dtype=str)
 quarantine=np.asarray([cm[x]['cluster_quarantined']=='true' for x in ids],dtype=bool)
 candidate=~quarantine
 arrays={k:z[k] for k in z.files}
 arrays.update({'cluster_id':cluster,'endpoint':endpoint,'assay_type':assay,
  'cluster_quarantined':quarantine,'within_dataset_primary_candidate':candidate})
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(out,**arrays)
 meta={'status':'LABEL_FREE_FEATURES_WITH_ENDPOINT_AND_WITHIN_DATASET_QC','rows':len(ids),
  'within_dataset_primary_candidate_records':int(candidate.sum()),
  'candidate_endpoint_counts':{ep:int(((endpoint==ep)&candidate).sum()) for ep in ('Kd','Ki')},
  'candidate_cluster_counts':{ep:len(set(cluster[(endpoint==ep)&candidate].tolist())) for ep in ('Kd','Ki')},
  'input_features_sha256':sha(a.features),'cluster_index_sha256':sha(a.clusters),'endpoint_index_sha256':sha(a.endpoints),
  'output_sha256':sha(out),'affinity_values_read':False,
  'caveat':'The FCFP array remains provisional until matched to the frozen training feature manifest. These candidate masks only address within-OpenPLBind exposure/chemistry/sequence clustering; training overlap is not yet audited.'}
 out.with_suffix('.manifest.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8');print(json.dumps(meta,indent=2))
if __name__=='__main__':main()

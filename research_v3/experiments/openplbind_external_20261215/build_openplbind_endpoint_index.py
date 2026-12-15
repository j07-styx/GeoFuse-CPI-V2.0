#!/usr/bin/env python3
"""Create a label-free OpenPLBind endpoint/assay cohort index.
Only reads endpoint names and assay provenance, never numerical affinity values.
"""
import argparse,csv,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def selected(path,cols):
 with Path(path).open(encoding='utf-8-sig',newline='') as f:
  r=csv.reader(f,delimiter='\t');h=next(r);ix={c:h.index(c) for c in cols};return [{c:x[j] for c,j in ix.items()} for x in r]
def read(path):
 with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--clusters',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 fields=['pdb_id','primary_metric','assay_type','assay_context']
 m=selected(a.manifest,fields);c=read(a.clusters)
 if len(m)!=4039 or len({r['pdb_id'] for r in m})!=4039:raise SystemExit('Unexpected full manifest structure')
 byid={r['pdb_id']:r for r in m};
 if len(c)!=727 or any(r['pdb_id'] not in byid for r in c):raise SystemExit('Cluster/manifest PDB ID mismatch')
 rows=[]
 for r in c:
  x=byid[r['pdb_id']];ep=x['primary_metric']
  if ep not in ('Kd','Ki'):raise ValueError(f"Unexpected endpoint {ep} for {r['pdb_id']}")
  rows.append({'pdb_id':r['pdb_id'],'endpoint':ep,'assay_type':x['assay_type'],'assay_context':x['assay_context'],
   'cluster_id':r['cluster_id'],'cluster_quarantined':r['cluster_quarantined'],
   'pre_freeze_exposure_seed':r['pre_freeze_exposure_seed'],'chemistry_review_required':r['chemistry_review_required'],
   'within_dataset_primary_candidate':r['within_dataset_primary_candidate']})
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
 eligible=[r for r in rows if r['within_dataset_primary_candidate']=='true']
 summary={'status':'LABEL_FREE_ENDPOINT_COHORT_INDEX_READY_NOT_TRAINING_OVERLAP_CLEARED','records':len(rows),
  'all_endpoint_counts':dict(Counter(r['endpoint'] for r in rows)),
  'within_dataset_primary_candidate_records':len(eligible),
  'within_dataset_primary_candidate_endpoint_counts':dict(Counter(r['endpoint'] for r in eligible)),
  'eligible_assay_type_by_endpoint':{ep:dict(Counter(r['assay_type'] for r in eligible if r['endpoint']==ep)) for ep in ('Kd','Ki')},
  'eligible_cluster_counts_by_endpoint':{ep:len({r['cluster_id'] for r in eligible if r['endpoint']==ep}) for ep in ('Kd','Ki')},
  'eligible_clusters_with_multiple_records_by_endpoint':{ep:sum(n>1 for n in Counter(r['cluster_id'] for r in eligible if r['endpoint']==ep).values()) for ep in ('Kd','Ki')},
  'input_manifest_sha256':sha(a.manifest),'cluster_index_sha256':sha(a.clusters),'output_sha256':sha(out),
  'affinity_values_read':False,'caveat':'These counts reflect only within-OpenPLBind sequence/chemistry quarantine. Exact pair and homology-cluster overlap with frozen GeoFuse training remains untested.'}
 out.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

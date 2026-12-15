#!/usr/bin/env python3
"""Conservative within-OpenPLBind sequence clustering for cohort QC only.

Smith-Waterman/BLOSUM62 connected components at >=30% identity and >=80%
coverage of the shorter sequence. This is not a substitute for the frozen
GeoFuse training homology-cluster overlap audit.
"""
import argparse,csv,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
import parasail

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
class UF:
 def __init__(self,n):self.p=list(range(n));self.sz=[1]*n
 def find(self,x):
  while self.p[x]!=x:self.p[x]=self.p[self.p[x]];x=self.p[x]
  return x
 def union(self,a,b):
  a=self.find(a);b=self.find(b)
  if a==b:return
  if self.sz[a]<self.sz[b]:a,b=b,a
  self.p[b]=a;self.sz[a]+=self.sz[b]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);ap.add_argument('--identity',type=float,default=.30);ap.add_argument('--shorter-coverage',type=float,default=.80);a=ap.parse_args()
 rows=read(a.input);
 seqs={r['sequence_sha256']:r['sequence'] for r in rows}; hashes=sorted(seqs); s=[seqs[h] for h in hashes]; n=len(s)
 uf=UF(n); edges=0; checked=0; matrix=parasail.blosum62
 for i in range(n):
  for j in range(i+1,n):
   checked+=1;res=parasail.sw_stats_striped_32(s[i],s[j],10,1,matrix)
   if not res.length:continue
   ident=res.matches/res.length;cov=min(1.0,res.length/min(len(s[i]),len(s[j])))
   if ident>=a.identity and cov>=a.shorter_coverage:uf.union(i,j);edges+=1
  if (i+1)%50==0 or i+1==n:print('SEQUENCE_ROWS',i+1,n,'PAIRS_CHECKED',checked,'EDGES',edges,flush=True)
 roots=sorted({uf.find(i) for i in range(n)},key=lambda root:min(hashes[k] for k in range(n) if uf.find(k)==root))
 root_id={r:f'OPB30C80_{k+1:04d}' for k,r in enumerate(roots)}
 seq_cluster={hashes[i]:root_id[uf.find(i)] for i in range(n)}
 cluster_members=defaultdict(list)
 for r in rows:cluster_members[seq_cluster[r['sequence_sha256']]].append(r)
 quarantined=set()
 for cid,members in cluster_members.items():
  if any(x['pre_freeze_exposure_seed']=='true' or x['sdf_mismatch_class']=='connectivity_or_bond_order' for x in members):quarantined.add(cid)
 outrows=[]
 for r in rows:
  cid=seq_cluster[r['sequence_sha256']]
  outrows.append({'pdb_id':r['pdb_id'],'sequence_sha256':r['sequence_sha256'],'cluster_id':cid,
   'cluster_size_records':len(cluster_members[cid]),'pre_freeze_exposure_seed':r['pre_freeze_exposure_seed'],
   'chemistry_review_required':str(r['sdf_mismatch_class']=='connectivity_or_bond_order').lower(),
   'cluster_quarantined':str(cid in quarantined).lower(),
   'within_dataset_primary_candidate':str(cid not in quarantined).lower()})
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(outrows[0]),delimiter='\t');w.writeheader();w.writerows(outrows)
 eligible=[r for r in outrows if r['within_dataset_primary_candidate']=='true']
 sizes=Counter(r['cluster_id'] for r in eligible)
 summary={'status':'WITHIN_DATASET_SEQUENCE_CLUSTERING_COMPLETE_NOT_TRAINING_OVERLAP_AUDIT','records':len(rows),'unique_sequences':n,
  'identity_threshold':a.identity,'shorter_sequence_coverage_threshold':a.shorter_coverage,'alignment':'Smith-Waterman local alignment, BLOSUM62, gap open 10, extension 1',
  'pairwise_comparisons':checked,'similarity_edges':edges,'connected_component_clusters':len(roots),
  'cluster_size_distribution_records':dict(sorted(Counter(len(v) for v in cluster_members.values()).items())),
  'quarantined_clusters':len(quarantined),'quarantined_records':sum(len(cluster_members[c]) for c in quarantined),
  'within_dataset_primary_candidate_records':len(eligible),'within_dataset_primary_candidate_clusters':len(sizes),
  'output_sha256':sha(out),'input_sha256':sha(a.input),
  'caveat':'These clusters are computed only among OpenPLBind candidates. They do not establish independence from GeoFuse training; all clusters must still be compared against the frozen training sequence/homology table.'}
 (out.with_suffix('.json')).write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

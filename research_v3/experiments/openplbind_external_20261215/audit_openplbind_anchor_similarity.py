#!/usr/bin/env python3
"""Compute nearest released V2.0 anchor similarities; this is not a complete training-overlap audit."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
def summary(x):return {'min':float(x.min()),'median':float(np.median(x)),'p90':float(np.quantile(x,.9)),'p95':float(np.quantile(x,.95)),'max':float(x.max()),'fraction_ge_0_7':float(np.mean(x>=.7))}
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--features',required=True);ap.add_argument('--anchors',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 z=np.load(a.features,allow_pickle=False);an=np.load(a.anchors,allow_pickle=False)
 keep=z['within_dataset_primary_candidate'].astype(bool);pi=z['sequence_embeddings'][z['sequence_index'][keep]].astype(np.float32);ci=z['morgan_binary_2048'][z['smiles_index'][keep]].astype(np.float32);ep=z['endpoint'][keep].astype(str)
 out={'status':'RELEASED_ANCHOR_SIMILARITY_QC_NOT_FULL_TRAINING_OVERLAP_AUDIT','rows':int(keep.sum()),'feature_sha256':sha(a.features),'anchor_sha256':sha(a.anchors),'anchor_count_per_head':{h:int(an[h+'__protein'].shape[0]) for h in ('davis','metz')},'heads':{},'limitations':['The released TRAIN_ANCHORS_NO_Y archive contains only a subset of model anchors, not the full training pair table.','Low similarity to this anchor subset is an OOD indicator, not proof of zero training overlap.','Exact compound-target and homology overlap remain untested.']}
 for h in ('davis','metz'):
  ap=an[h+'__protein'];ac=an[h+'__chemical'];center=an[h+'__center']
  dot=ci@ac.T;cs=dot/np.maximum(ci.sum(1)[:,None]+ac.sum(1)[None,:]-dot,1e-6)
  ps=unit(pi-center)@unit(ap-center).T
  out['heads'][h]={}
  for e in ('Kd','Ki'):
   mask=ep==e
   if not mask.any():continue
   out['heads'][h][e]={'n':int(mask.sum()),'max_chemical_tanimoto':summary(cs[mask].max(1)),'max_centered_protein_cosine':summary(ps[mask].max(1))}
 outp=Path(a.output);outp.parent.mkdir(parents=True,exist_ok=True);outp.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out,indent=2))
if __name__=='__main__':main()

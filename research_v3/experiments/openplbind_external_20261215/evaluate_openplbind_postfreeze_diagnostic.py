#!/usr/bin/env python3
"""Post-freeze exploratory label diagnostic using manifest p_activity, not suspect nM field."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr,spearmanr
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def metrics(y,p,g,rng):
 e=p-y;u=np.unique(g);per=np.asarray([np.mean(e[g==k]**2) for k in u],float)
 out={'n':len(y),'rmse':float(np.sqrt(np.mean(e*e))),'mae':float(np.mean(np.abs(e))),'bias_prediction_minus_observed':float(np.mean(e)),'pearson_r':float(pearsonr(y,p).statistic),'spearman_rho':float(spearmanr(y,p).statistic),'cluster_count':len(u),'cluster_macro_rmse':float(np.sqrt(per.mean()))}
 b=[]
 for _ in range(5000):
  ix=rng.integers(0,len(u),len(u));b.append(float(np.sqrt(per[ix].mean())))
 out['cluster_bootstrap_95pct_ci']=[float(np.quantile(b,.025)),float(np.quantile(b,.975))]
 return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--predictions',required=True);ap.add_argument('--refined',required=True);ap.add_argument('--manifest',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 pred=read(a.predictions);ref=read(a.refined);man=read(a.manifest);by={r['pdb_id']:r for r in ref};bm={r['pdb_id']:r for r in man}
 assert len(pred)==688 and len({r['pdb_id'] for r in pred})==688
 assert set(r['pdb_id'] for r in pred)<=set(by) and set(r['pdb_id'] for r in pred)<=set(bm)
 joined=[];discrepancies=[]
 for r in pred:
  src=by[r['pdb_id']];m=bm[r['pdb_id']]
  assert src['qualifier']=='=' and src['combined_status']=='pass' and src['primary_metric']==r['endpoint']
  assert m['numeric_ready']=='True' and m['qualifier']=='=' and m['primary_metric']==r['endpoint']
  y=float(m['p_activity']);assert np.isfinite(y)
  calc=9.0-np.log10(float(src['normalized_value_nM']))
  if abs(y-calc)>.05:discrepancies.append({'pdb_id':r['pdb_id'],'endpoint':r['endpoint'],'p_activity_manifest':y,'p_activity_from_refined_nM':float(calc),'difference':float(y-calc),'source_value':m.get('value'),'source_unit':m.get('unit'),'normalization_method':m.get('normalization_method')})
  joined.append((r,m,y))
 result={'status':'POST_FREEZE_EXPLORATORY_LABEL_DIAGNOSTIC_USING_MANIFEST_P_ACTIVITY_NOT_INDEPENDENT_EXTERNAL_VALIDATION','prediction_file_sha256':sha(a.predictions),'refined_source_sha256':sha(a.refined),'full_manifest_sha256':sha(a.manifest),'prediction_rows':len(pred),'labels_opened_after_prediction_freeze':True,'model_selection_or_calibration_on_external_labels':False,'label_source':'training_manifest.tsv p_activity field; normalized_value_nM in refined TSV is not used as the response because unit/parser discrepancies were detected.','refined_nM_conversion_discrepancies':{'count':len(discrepancies),'examples':discrepancies[:15]},'endpoint_results':{},'limitations':['Exact compound-target pair overlap and sequence/homology overlap against GeoFuse training data have not been checked.','DAVIS/METZ heads are pKd-trained; Ki is interpreted as pKi-like pAffinity for descriptive transfer only.','This retrospective diagnostic is exploratory, not independent external validation.','Ten pre-freeze exposure seeds and their within-dataset sequence clusters were excluded before prediction freeze.']}
 for ep in ('Kd','Ki'):
  rows=[x for x in joined if x[0]['endpoint']==ep];
  if not rows:continue
  y=np.asarray([x[2] for x in rows],float);g=np.asarray([x[0]['cluster_id'] for x in rows],str)
  result['endpoint_results'][ep]={'n':len(rows),'assay_type_counts':{a:sum(x[0]['assay_type']==a for x in rows) for a in sorted(set(x[0]['assay_type'] for x in rows))},'target':'pKd' if ep=='Kd' else 'pKi (pAffinity from Ki)','observed_p_activity_range':[float(y.min()),float(y.max())],'heads':{}}
  for head,col in [('davis','geofuse_v2_davis_pKd'),('metz','geofuse_v2_metz_pKd')]:
   p=np.asarray([float(x[0][col]) for x in rows],float)
   result['endpoint_results'][ep]['heads'][head]=metrics(y,p,g,np.random.default_rng(20261215+(0 if ep=='Kd' else 100)+(0 if head=='davis' else 1)))
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()

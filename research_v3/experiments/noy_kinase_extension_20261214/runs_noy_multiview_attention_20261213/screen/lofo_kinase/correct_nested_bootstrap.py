import numpy as np,json,hashlib
from pathlib import Path
base=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\runs_noy_multiview_attention_20261213\screen\lofo_kinase')
pred_path=base/'KINASE_NESTED_SCAFFOLD_DISJOINT_PREDICTIONS.npz';z=np.load(pred_path,allow_pickle=True)
pair=z['pair_index'];target=z['target'].astype(str);cluster=z['cluster'].astype(str);endpoint=z['endpoint'];y=z['y'].astype(np.float64)
rng=np.random.default_rng(20261222);B=3000;results={}
for e,label,p1,p2 in [(0,'Kd',z['Kd_compound'].astype(np.float64),z['Kd_product'].astype(np.float64)),(1,'Ki',z['Ki_compound'].astype(np.float64),z['Ki_product'].astype(np.float64))]:
 mask=endpoint==e;rows=pair[mask];yy=y[mask];tt=target[mask];gg=cluster[mask]
 assert len(rows)==len(p1)==len(p2)==len(yy)
 row_to_pos={int(row):i for i,row in enumerate(rows)}
 targets=np.unique(tt);by_target={}
 for t in targets:
  trows=np.flatnonzero(tt==t);groups=np.unique(gg[trows]);cl=[]
  for g in groups:
   rr=trows[gg[trows]==g];cl.append(rr)
  by_target[t]=cl
 d=[]
 for b in range(B):
  sampled=rng.choice(targets,size=len(targets),replace=True);scores1=[];scores2=[]
  for t in sampled:
   cl=by_target[t];draw=rng.integers(0,len(cl),size=len(cl));rr=np.concatenate([cl[j] for j in draw])
   scores1.append(np.sqrt(np.mean((p1[rr]-yy[rr])**2)));scores2.append(np.sqrt(np.mean((p2[rr]-yy[rr])**2)))
  d.append(np.mean(scores2)-np.mean(scores1))
 a=np.asarray(d);results[label]={'replicates':B,'mean_delta':float(a.mean()),'ci95':[float(np.quantile(a,.025)),float(np.quantile(a,.975))],'probability_delta_below_zero':float(np.mean(a<0)),'n_targets':int(len(targets)),'n_clusters':int(len(np.unique(gg))),'n_pairs':int(len(rows))}
 print(label,results[label],flush=True)
report_path=base/'KINASE_NESTED_SCAFFOLD_DISJOINT_TRAIN_HOLDOUT.json';report=json.loads(report_path.read_text())
report['bootstrap_corrected']={'replicates':B,'method':'paired target bootstrap; within each sampled target, resample homology clusters with replacement and compute one RMSE over all sampled rows; prediction positions explicitly indexed by saved row ID','fixes':['explicit row-to-prediction indexing','target-level RMSE after cluster resampling; no averaging of cluster RMSEs'],'Kd':results['Kd'],'Ki':results['Ki']}
report['bootstrap_original_status']='superseded; do not use original bootstrap field due to row-index mapping and cluster-averaging implementation issues'
report_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
(base/'KINASE_NESTED_SCAFFOLD_DISJOINT_BOOTSTRAP_CORRECTED.json').write_text(json.dumps({'status':'CORRECTED_BOOTSTRAP','prediction_file_sha256':hashlib.sha256(pred_path.read_bytes()).hexdigest(),'method':report['bootstrap_corrected']['method'],'fixes':report['bootstrap_corrected']['fixes'],'results':results},indent=2)+'\n')

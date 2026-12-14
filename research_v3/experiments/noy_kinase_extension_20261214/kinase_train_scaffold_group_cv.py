from pathlib import Path
import importlib.util,numpy as np,json,torch
out=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214')
spec=importlib.util.spec_from_file_location('geo_runner',out/'run_noy_multiview_attention.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.source_lock();d=m.Data('lofo_kinase','cuda');tr=d.roles['train']
groups=np.random.default_rng(20261219).permutation(np.unique(d.group[tr]));folds=np.array_split(groups,3)
seeds=[11,22,33];lambdas=[.1,1.,10.]
res={'status':'TRAIN_ONLY_HOMOLOGY_CV_SCAFFOLD_STRATIFIED','split':'lofo_kinase_train_partition','test_labels_accessed':False,'validation_labels_accessed':False,'folds':3,'seeds':seeds,'anchors':256,'results':[]}
def sim(x,a):
 dot=x@a.T
 return dot/(x.square().sum(1)[:,None]+a.square().sum(1)[None,:]-dot).clamp_min(1e-8)
def chunks(ix):
 for i in range(0,len(ix),1024):yield ix[i:i+1024]
for fi,vg in enumerate(folds):
 va=tr[np.isin(d.group[tr],vg)];ti=tr[~np.isin(d.group[tr],vg)];train_scaf=set(d.scaffold[ti])
 for e,label in [(0,'Kd'),(1,'Ki')]:
  train=ti[d.endpoint[ti]==e];valid=va[d.endpoint[va]==e];
  if len(valid)<10:continue
  mu_fold=float(d.y[train].mean());novel=~np.isin(d.scaffold[valid],list(train_scaf))
  for sd in seeds:
   rr=np.random.default_rng(sd+fi*100);u=np.unique(np.stack([d.cidx[train],d.pidx[train]],axis=1),axis=0,return_index=True)[1];cand=train[u];anc=rr.choice(cand,size=min(256,len(cand)),replace=False)
   am=torch.as_tensor(d.m[d.cidx[anc]].astype(np.float32),device=d.device);af=torch.as_tensor(d.f[d.cidx[anc]].astype(np.float32),device=d.device);pa=d.p[d.pidx[anc]]
   def kval(ix):
    cm=torch.as_tensor(d.m[d.cidx[ix]].astype(np.float32),device=d.device);cf=torch.as_tensor(d.f[d.cidx[ix]].astype(np.float32),device=d.device)
    kc=.5*sim(cm,am)+.5*sim(cf,af);kp=(1.+(d.p[d.pidx[ix]]@pa.T)/1280.)*.5
    return kc.cpu().numpy(),(kc*kp).cpu().numpy()
   gcc=np.zeros((len(anc),len(anc)));gcp=np.zeros_like(gcc);gpp=np.zeros_like(gcc);cc=np.zeros(len(anc));cp=np.zeros(len(anc))
   for ix in chunks(train):
    kc,kp=kval(ix);kc=kc.astype(np.float64);kp=kp.astype(np.float64);yb=(d.y[ix]-mu_fold).astype(np.float64)
    gcc+=kc.T@kc;gcp+=kc.T@kp;gpp+=kp.T@kp;cc+=kc.T@yb;cp+=kp.T@yb
   for name,alpha in [('compound_only',1.),('protein_product',0.)]:
    gram=alpha*alpha*gcc+alpha*(1-alpha)*(gcp+gcp.T)+(1-alpha)**2*gpp;cross=alpha*cc+(1-alpha)*cp;scores=[];preds=[]
    for lam in lambdas:
     coef=np.linalg.solve(gram+lam*np.eye(len(anc)),cross);pp=[]
     for ix in chunks(valid):
      kc,kp=kval(ix);pp.append((alpha*kc+(1-alpha)*kp)@coef+mu_fold)
     pv=np.concatenate(pp).astype(np.float32);preds.append(pv);scores.append(m.target_macro(d.y[valid],pv,d.target[valid]))
    j=int(np.argmin(scores));pv=preds[j]
    for stratum,mask in [('shared',~novel),('novel',novel)]:
     ix=valid[mask];metric=m.target_macro(d.y[ix],pv[mask],d.target[ix]) if len(ix) else None
     res['results'].append({'fold':fi,'endpoint':label,'seed':sd,'model':name,'stratum':stratum,'selected_lambda':lambdas[j],'overall_validation_target_macro_RMSE':float(scores[j]),'stratum_target_macro_RMSE':metric,'pairs':int(len(ix)),'targets':int(len(np.unique(d.target[ix])))})
 print('FOLD',fi,'complete',flush=True)
summary={}
for ep in ['Kd','Ki']:
 summary[ep]={}
 for st in ['shared','novel']:
  vals={}
  for model in ['compound_only','protein_product']:
   q=[x['stratum_target_macro_RMSE'] for x in res['results'] if x['endpoint']==ep and x['stratum']==st and x['model']==model and x['stratum_target_macro_RMSE'] is not None]
   vals[model]={'mean':float(np.mean(q)),'sd':float(np.std(q,ddof=1)),'n':len(q)}
  a=np.array([x['stratum_target_macro_RMSE'] for x in res['results'] if x['endpoint']==ep and x['stratum']==st and x['model']=='protein_product' and x['stratum_target_macro_RMSE'] is not None]);b=np.array([x['stratum_target_macro_RMSE'] for x in res['results'] if x['endpoint']==ep and x['stratum']==st and x['model']=='compound_only' and x['stratum_target_macro_RMSE'] is not None]);summary[ep][st]={'models':vals,'paired_delta_mean':float(np.mean(a-b)),'wins_product':int((a<b).sum()),'n':len(a)}
res['summary']=summary;(out/'KINASE_TRAIN_ONLY_SCAFFOLD_GROUP_CV_3FOLD.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(summary,indent=2))

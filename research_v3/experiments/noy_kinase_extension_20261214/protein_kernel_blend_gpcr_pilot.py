from pathlib import Path
import importlib.util,numpy as np,json,torch
out=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214')
spec=importlib.util.spec_from_file_location('geo_runner',out/'run_noy_multiview_attention.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.source_lock();d=m.Data('lofo_GPCR','cuda');tr,va=d.roles['train'],d.roles['val']
alphas=[0.,.25,.5,.75,1.];lambdas=[.1,1.,10.];seeds=[11,22,33,44,55]
res={'status':'VALIDATION_ONLY_PSD_KERNEL_BLEND_PILOT','split':'lofo_GPCR','test_labels_accessed':False,'anchor_unit':'unique compound-protein pairs','anchors':256,'alpha_grid':alphas,'ridge_grid':lambdas,'endpoints':{}}
def sim(x,a):
 dot=x@a.T
 return dot/(x.square().sum(1)[:,None]+a.square().sum(1)[None,:]-dot).clamp_min(1e-8)
def chunks(ix):
 for i in range(0,len(ix),1024):yield ix[i:i+1024]
for e,label in [(0,'Kd'),(1,'Ki')]:
 ti=tr[d.endpoint[tr]==e];vi=va[d.endpoint[va]==e];out=[]
 for sd in seeds:
  rng=np.random.default_rng(sd);u=np.unique(np.stack([d.cidx[ti],d.pidx[ti]],axis=1),axis=0,return_index=True)[1];cand=ti[u];anc=rng.choice(cand,size=min(256,len(cand)),replace=False)
  am=torch.as_tensor(d.m[d.cidx[anc]].astype(np.float32),device=d.device);af=torch.as_tensor(d.f[d.cidx[anc]].astype(np.float32),device=d.device);pa=d.p[d.pidx[anc]]
  def kval(ix):
   cm=torch.as_tensor(d.m[d.cidx[ix]].astype(np.float32),device=d.device);cf=torch.as_tensor(d.f[d.cidx[ix]].astype(np.float32),device=d.device)
   kc=.5*sim(cm,am)+.5*sim(cf,af);kp=(1.+(d.p[d.pidx[ix]]@pa.T)/1280.)*.5
   return kc.cpu().numpy(),(kc*kp).cpu().numpy()
  gcc=np.zeros((len(anc),len(anc)));gcp=np.zeros_like(gcc);gpp=np.zeros_like(gcc);cc=np.zeros(len(anc));cp=np.zeros(len(anc))
  for ix in chunks(ti):
   kc,kp=kval(ix);y=(d.y[ix]-d.mu[e]).astype(np.float64);kc=kc.astype(np.float64);kp=kp.astype(np.float64)
   gcc+=kc.T@kc;gcp+=kc.T@kp;gpp+=kp.T@kp;cc+=kc.T@y;cp+=kp.T@y
  scores={}
  for alpha in alphas:
   gram=alpha*alpha*gcc+alpha*(1-alpha)*(gcp+gcp.T)+(1-alpha)**2*gpp;cross=alpha*cc+(1-alpha)*cp
   for lam in lambdas:
    coef=np.linalg.solve(gram+lam*np.eye(len(anc)),cross);pred=[]
    for ix in chunks(vi):
     kc,kp=kval(ix);pred.append((alpha*kc+(1-alpha)*kp)@coef+d.mu[e])
    p=np.concatenate(pred).astype(np.float32);score=m.target_macro(d.y[vi],p,d.target[vi]);scores[(alpha,lam)]=score
  best=min(scores,key=scores.get);out.append({'seed':sd,'best_alpha':best[0],'best_lambda':best[1],'best_validation_target_macro_RMSE':scores[best],'grid_scores':{str(k):v for k,v in scores.items()}})
 res['endpoints'][label]={'per_seed':out,'mean_best_score':float(np.mean([x['best_validation_target_macro_RMSE'] for x in out])),'selected_alpha_counts':{str(a):sum(x['best_alpha']==a for x in out) for a in alphas}}
 print(label,res['endpoints'][label]['mean_best_score'],res['endpoints'][label]['selected_alpha_counts'],flush=True)
p=out_path=out_dir=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214\runs_noy_multiview_attention_20261213\screen\lofo_kinase\GPCR_PROTEIN_KERNEL_BLEND_VALIDATION_PILOT.json')
p.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n');print('SAVED',p)

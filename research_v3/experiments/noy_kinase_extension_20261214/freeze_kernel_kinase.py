from pathlib import Path
import importlib.util,numpy as np,json,torch,hashlib
out=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214')
spec=importlib.util.spec_from_file_location('geo_runner',out/'run_noy_multiview_attention.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.source_lock();d=m.Data('lofo_kinase','cuda');tr,va,te=[d.roles[x] for x in ['train','val','test']]
blend=json.loads((out/'runs_noy_multiview_attention_20261213'/'screen'/'lofo_kinase'/'PROTEIN_KERNEL_BLEND_VALIDATION_PILOT.json').read_text())
seeds=m.SEEDS; alphas=[0.,.25,.5,.75,1.];lams=m.RIDGE+[10.]
pred={'pair_id':d.ids[te]};meta={'status':'PREDICTIONS_FROZEN_UNSCORED','split':'lofo_kinase','seeds':seeds,'anchor_unit':'unique compound-protein pairs','anchors':256,'validation_selected':True,'test_labels_loaded':False,'models':{},'input_lock_sha256':m.sha(out/'TRAINING_INPUT_LOCK_RANKING_PILOT_V2.json')}
def sim(x,a):
 dot=x@a.T
 return dot/(x.square().sum(1)[:,None]+a.square().sum(1)[None,:]-dot).clamp_min(1e-8)
def chunks(ix):
 for i in range(0,len(ix),1024):yield ix[i:i+1024]
for sd in seeds:
 rng=np.random.default_rng(sd);rec=blend['endpoints'];
 for e,label in [(0,'Kd'),(1,'Ki')]:
  ti=tr[d.endpoint[tr]==e];qi=te[d.endpoint[te]==e]
  u=np.unique(np.stack([d.cidx[ti],d.pidx[ti]],axis=1),axis=0,return_index=True)[1];cand=ti[u];anc=rng.choice(cand,size=min(256,len(cand)),replace=False)
  am=torch.as_tensor(d.m[d.cidx[anc]].astype(np.float32),device=d.device);af=torch.as_tensor(d.f[d.cidx[anc]].astype(np.float32),device=d.device);pa=d.p[d.pidx[anc]]
  def kval(ix):
   cm=torch.as_tensor(d.m[d.cidx[ix]].astype(np.float32),device=d.device);cf=torch.as_tensor(d.f[d.cidx[ix]].astype(np.float32),device=d.device)
   kc=.5*sim(cm,am)+.5*sim(cf,af);kp=(1.+(d.p[d.pidx[ix]]@pa.T)/1280.)*.5
   return kc.cpu().numpy(),(kc*kp).cpu().numpy()
  # Freeze three arms using validation-only choices; shared anchors within seed/endpoint.
  b=rec[label]['per_seed'][seeds.index(sd)]; chosen_alpha=float(b['best_alpha']);chosen_lam=float(b['best_lambda'])
  cfgs={'compound_only':(1.,min(lams,key=lambda l:b['grid_scores'][str((1.0,l))])),'protein_product':(0.,min(lams,key=lambda l:b['grid_scores'][str((0.0,l))])),'blend_selected':(chosen_alpha,chosen_lam)}
  gcc=np.zeros((len(anc),len(anc)));gcp=np.zeros_like(gcc);gpp=np.zeros_like(gcc);cc=np.zeros(len(anc));cp=np.zeros(len(anc))
  for ix in chunks(ti):
   kc,kp=kval(ix);kc=kc.astype(np.float64);kp=kp.astype(np.float64);yb=(d.y[ix]-d.mu[e]).astype(np.float64)
   gcc+=kc.T@kc;gcp+=kc.T@kp;gpp+=kp.T@kp;cc+=kc.T@yb;cp+=kp.T@yb
  for name,(alpha,lam) in cfgs.items():
   gram=alpha*alpha*gcc+alpha*(1-alpha)*(gcp+gcp.T)+(1-alpha)**2*gpp;cross=alpha*cc+(1-alpha)*cp;coef=np.linalg.solve(gram+lam*np.eye(len(anc)),cross)
   ps=[]
   for ix in chunks(qi):
    kc,kp=kval(ix);ps.append((alpha*kc+(1-alpha)*kp)@coef+d.mu[e])
   vals=np.concatenate(ps).astype(np.float32);pred.setdefault(name+'_'+str(sd),np.full(len(te),np.nan,np.float32))[d.endpoint[te]==e]=vals
   meta['models'].setdefault(name,{})[label+'_'+str(sd)]={'alpha':alpha,'lambda':lam,'anchor_pair_ids_sha256':hashlib.sha256('\n'.join(d.ids[anc]).encode()).hexdigest()}
 for k,v in list(pred.items()):
  if k!='pair_id': assert np.isfinite(v).all()
base=out/'runs_noy_multiview_attention_20261213'/'screen'/'lofo_kinase'
np.savez_compressed(base/'PREDICTIONS_KERNEL_NOY.npz',**pred)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
meta['prediction_sha256']=sha(base/'PREDICTIONS_KERNEL_NOY.npz');meta['status']='PREDICTIONS_FROZEN_UNSCORED'
(base/'FREEZE_KERNEL.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps(meta,indent=2))

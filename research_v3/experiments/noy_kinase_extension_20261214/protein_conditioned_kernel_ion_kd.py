from pathlib import Path
import importlib.util,numpy as np,json,torch
out=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214')
spec=importlib.util.spec_from_file_location('geo_runner',out/'run_noy_multiview_attention.py'); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.source_lock(); d=m.Data('lofo_ion_channel','cuda')
seeds=[11,22,33,44,55]; lambdas=[.1,1.,10.]
result={'status':'VALIDATION_ONLY_PSD_PROTEIN_CONDITIONED_KERNEL_PILOT','test_labels_accessed':False,'split':'lofo_ion_channel','seeds':seeds,'lambda_grid':lambdas,'anchor_count':256,'kernel':'chemical generalized Tanimoto multiplied by PSD-shifted ESM2 protein cosine (1+cosine)/2','endpoints':{}}
tr,va=d.roles['train'],d.roles['val']
def sim(x,a):
 dot=x@a.T
 return dot/(x.square().sum(1)[:,None]+a.square().sum(1)[None,:]-dot).clamp_min(1e-8)
def chunks(ix):
 for i in range(0,len(ix),1024): yield ix[i:i+1024]
for e,label in [(0,'Kd')]:
 ti=tr[d.endpoint[tr]==e]; vi=va[d.endpoint[va]==e]
 if not len(vi): continue
 scores={'compound_only':[],'protein_conditioned':[]}; chosen={'compound_only':[],'protein_conditioned':[]}
 for sd in seeds:
  rng=np.random.default_rng(sd); pairs=np.unique(np.stack([d.cidx[ti],d.pidx[ti]],axis=1),axis=0,return_index=True)[1]; candidates=ti[pairs]; anchors=rng.choice(candidates,size=min(256,len(candidates)),replace=False)
  am=torch.as_tensor(d.m[d.cidx[anchors]].astype(np.float32),device=d.device); af=torch.as_tensor(d.f[d.cidx[anchors]].astype(np.float32),device=d.device)
  def kval(ix,conditioned):
   cm=torch.as_tensor(d.m[d.cidx[ix]].astype(np.float32),device=d.device); cf=torch.as_tensor(d.f[d.cidx[ix]].astype(np.float32),device=d.device)
   kc=.5*sim(cm,am)+.5*sim(cf,af)
   if conditioned:
    pp=d.p[d.pidx[ix]]; pa=d.p[d.pidx[anchors]]
    kp=(1.0+(pp@pa.T)/1280.)*.5
    return (kc*kp).cpu().numpy()
   return kc.cpu().numpy()
  for name,conditioned in [('compound_only',False),('protein_conditioned',True)]:
   gram=np.zeros((len(anchors),len(anchors)),np.float64); cross=np.zeros(len(anchors),np.float64)
   for ix in chunks(ti):
    K=kval(ix,conditioned).astype(np.float64); gram+=K.T@K; cross+=K.T@(d.y[ix]-d.mu[e])
   coeff=[np.linalg.solve(gram+lam*np.eye(len(anchors)),cross) for lam in lambdas]
   preds=[np.concatenate([(kval(ix,conditioned)@a+d.mu[e]).astype(np.float32) for ix in chunks(vi)]) for a in coeff]
   vals=[m.target_macro(d.y[vi],p,d.target[vi]) for p in preds]; j=int(np.argmin(vals))
   scores[name].append(float(vals[j])); chosen[name].append(lambdas[j])
 result['endpoints'][label]={name:{'validation_target_macro_RMSE_mean':float(np.mean(v)),'sd_across_anchor_seeds':float(np.std(v,ddof=1)),'per_seed':v,'selected_lambda':chosen[name]} for name,v in scores.items()}
 print(label,result['endpoints'][label],flush=True)
dest=out/'runs_noy_multiview_attention_20261213'/'screen'/'lofo_ion_channel'/'ION_CHANNEL_KD_PROTEIN_CONDITIONED_KERNEL_PAIR_ANCHOR_PSD_VALIDATION_PILOT.json'
dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('SAVED',dest)

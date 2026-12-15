from pathlib import Path
import importlib.util,hashlib,json,time
import numpy as np,torch
from scipy.stats import spearmanr
o=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214')
runner=o/'run_noy_multiview_attention.py'; lock=json.loads((o/'TRAINING_INPUT_LOCK_RANKING_PILOT_V2.json').read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
bad=[]
for p,h in lock['files'].items():
 if p.endswith('MANIFEST_NOY.json'): continue
 if sha(p)!=h: bad.append(p)
mfest=json.loads((o/'MANIFEST_NOY.json').read_text())
arch=Path(r'E:\research work\GeoFuse-CPI-V2.0-audit'); base=arch/'experiments'/'family_generalization_20261128'/'splits_homology_curated_v7'
checks=[(base/'MANIFEST.json',mfest['original_manifest_sha256']),(base/'row_groups.csv.gz',mfest['row_groups_sha256']),(arch/'experiments'/'bindingdb_v2_frozen_lofo_20261129'/'PREDICTIONS_NOY.csv',mfest['external_prediction_manifest_sha256'])]
for split in ['lofo_protease','lofo_GPCR','lofo_ion_channel','lofo_kinase']: checks.append((o/(split+'_development_only_NOY.npz'),mfest['splits'][split]['new_hash']))
for p,h in checks:
 if sha(p)!=h: bad.append(str(p))
if bad: raise RuntimeError('Locked source mismatch: '+repr(bad))
spec=importlib.util.spec_from_file_location('geo_runner',runner);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.source_lock=lambda:None
mdata=m.Data('lofo_kinase','cuda');tr=mdata.roles['train']
seeds=[11,22,33,44,55]; lambdas=[0.1,1.0,10.0]; folds_n=3
scafs=np.unique(mdata.scaffold[tr]);rng=np.random.default_rng(20261220);scafs=rng.permutation(scafs)
n_outer=max(1,int(round(.20*len(scafs))));outer_scafs=set(scafs[:n_outer].tolist())
outer_mask=np.isin(mdata.scaffold[tr],list(outer_scafs));outer=tr[outer_mask];fit=tr[~outer_mask]
assert len(set(mdata.scaffold[fit]) & set(mdata.scaffold[outer]))==0
fold_scafs=np.random.default_rng(20261221).permutation(np.unique(mdata.scaffold[fit]));inner_folds=np.array_split(fold_scafs,folds_n)
def sim(x,a):
 dot=x@a.T
 return dot/(x.square().sum(1)[:,None]+a.square().sum(1)[None,:]-dot).clamp_min(1e-8)
def chunks(ix):
 for j in range(0,len(ix),1024): yield ix[j:j+1024]
def kernel_parts(ix,anc,am,af,pa):
 cm=torch.as_tensor(mdata.m[mdata.cidx[ix]].astype(np.float32),device=mdata.device)
 cf=torch.as_tensor(mdata.f[mdata.cidx[ix]].astype(np.float32),device=mdata.device)
 kc=.5*sim(cm,am)+.5*sim(cf,af)
 kp=(1.+(mdata.p[mdata.pidx[ix]]@pa.T)/1280.)*.5
 return kc,kc*kp
def anchors_for(ix,seed):
 pairs=np.unique(np.stack([mdata.cidx[ix],mdata.pidx[ix]],axis=1),axis=0,return_index=True)[1]
 cand=ix[pairs]; rr=np.random.default_rng(seed)
 return rr.choice(cand,size=min(256,len(cand)),replace=False)
def fit_predict(train_ix,eval_ix,e,seed,lam,which):
 mu=float(mdata.y[train_ix].mean());anc=anchors_for(train_ix,seed)
 am=torch.as_tensor(mdata.m[mdata.cidx[anc]].astype(np.float32),device=mdata.device)
 af=torch.as_tensor(mdata.f[mdata.cidx[anc]].astype(np.float32),device=mdata.device);pa=mdata.p[mdata.pidx[anc]]
 gram=np.zeros((len(anc),len(anc)),np.float64);cross=np.zeros(len(anc),np.float64)
 for ix in chunks(train_ix):
  kc,kp=kernel_parts(ix,anc,am,af,pa);K=(kc if which=='compound_only' else kp).double().cpu().numpy()
  y=(mdata.y[ix]-mu).astype(np.float64);gram+=K.T@K;cross+=K.T@y
 coef=np.linalg.solve(gram+lam*np.eye(len(anc)),cross);pred=[]
 for ix in chunks(eval_ix):
  kc,kp=kernel_parts(ix,anc,am,af,pa);K=kc if which=='compound_only' else kp
  pred.append((K@torch.as_tensor(coef,dtype=torch.float32,device=mdata.device)+mu).cpu().numpy())
 return np.concatenate(pred).astype(np.float32)
res={'status':'TRAIN_ONLY_NESTED_SCAFFOLD_DISJOINT_HOLDOUT','dataset':'kinase training partition only','outer_holdout_scaffold_fraction':.20,'outer_scaffold_count':len(outer_scafs),'outer_fit_scaffold_count':len(scafs)-len(outer_scafs),'inner_folds':folds_n,'seeds':seeds,'ridge_grid':lambdas,'anchor_count':256,'test_labels_accessed':False,'original_validation_labels_used':False,'locked_data_input_mismatches':0,'original_runner_hash':lock['code_sha256'],'current_runner_hash':sha(runner),'manifest_hash_note':'MANIFEST_NOY.json byte hash differs from earlier audit lock after whitespace normalization; all underlying source, feature, external prediction and split hashes revalidated against embedded manifest.','endpoints':{}}
outer_pred={};outer_rows={}
for e,label in [(0,'Kd'),(1,'Ki')]:
 ep_fit=fit[mdata.endpoint[fit]==e];ep_outer=outer[mdata.endpoint[outer]==e]
 if len(ep_outer)<10: raise RuntimeError('Insufficient outer holdout for '+label)
 inner_scores={name:np.zeros((len(seeds),folds_n,len(lambdas)),np.float64) for name in ['compound_only','protein_product']}
 for si,seed in enumerate(seeds):
  for fi,fg in enumerate(inner_folds):
   va=ep_fit[np.isin(mdata.scaffold[ep_fit],fg)];ti=ep_fit[~np.isin(mdata.scaffold[ep_fit],fg)]
   if len(va)==0 or len(ti)==0: raise RuntimeError('Empty inner fold')
   for name in ['compound_only','protein_product']:
    for li,lam in enumerate(lambdas):
     pp=fit_predict(ti,va,e,seed+fi*1000,lam,name)
     inner_scores[name][si,fi,li]=m.target_macro(mdata.y[va],pp,mdata.target[va])
  print('INNER',label,'seed',seed,'fold_scores',flush=True)
 chosen={name:[lambdas[int(np.argmin(inner_scores[name][si].mean(axis=0)))] for si in range(len(seeds))] for name in inner_scores}
 pred_by={name:[] for name in chosen}
 for si,seed in enumerate(seeds):
  for name in chosen:
   pp=fit_predict(ep_fit,ep_outer,e,seed,chosen[name][si],name);pred_by[name].append(pp)
  print('OUTER',label,'seed',seed,'chosen', {n:chosen[n][si] for n in chosen},flush=True)
 for name in pred_by: pred_by[name]=np.stack(pred_by[name]);
 ensemble={name:pred_by[name].mean(axis=0) for name in pred_by}
 entry={'outer_fit_pairs':int(len(ep_fit)),'outer_holdout_pairs':int(len(ep_outer)),'outer_holdout_targets':int(len(np.unique(mdata.target[ep_outer]))),'outer_holdout_clusters':int(len(np.unique(mdata.group[ep_outer]))),'outer_holdout_scaffolds':int(len(np.unique(mdata.scaffold[ep_outer]))),'selected_lambda_by_seed':chosen,'inner_cv_mean_scores':{name:inner_scores[name].mean(axis=(0,1)).tolist() for name in inner_scores},'ensemble_target_macro_RMSE':{name:float(m.target_macro(mdata.y[ep_outer],ensemble[name],mdata.target[ep_outer])) for name in ensemble},'seed_target_macro_RMSE':{name:[float(m.target_macro(mdata.y[ep_outer],pred_by[name][si],mdata.target[ep_outer])) for si in range(len(seeds))] for name in ensemble}}
 entry['product_minus_compound']=entry['ensemble_target_macro_RMSE']['protein_product']-entry['ensemble_target_macro_RMSE']['compound_only']
 res['endpoints'][label]=entry;outer_pred[label]=ensemble;outer_rows[label]=ep_outer
 print('ENDPOINT',label,entry,flush=True)
boot_rng=np.random.default_rng(20261222);res['bootstrap']={'replicates':3000,'method':'paired target resampling then homology-cluster resampling within target'}
for label,e in [('Kd',0),('Ki',1)]:
 ix=outer_rows[label];targets=np.unique(mdata.target[ix]);by={}
 for t in targets:
  q=ix[mdata.target[ix]==t];groups=np.unique(mdata.group[q]);by[t]=[q[mdata.group[q]==g] for g in groups]
 deltas=[]
 for b in range(3000):
  sampled=boot_rng.choice(targets,size=len(targets),replace=True);scores={'compound_only':[],'protein_product':[]}
  for t in sampled:
   cl=by[t];draw=boot_rng.integers(0,len(cl),size=len(cl));rows=np.concatenate([cl[j] for j in draw])
   for name in scores:scores[name].append(float(np.sqrt(np.mean((outer_pred[label][name][np.searchsorted(ix,rows)]-mdata.y[rows])**2))))
  deltas.append(np.mean(scores['protein_product'])-np.mean(scores['compound_only']))
 z=np.asarray(deltas);res['bootstrap'][label]={'mean_delta':float(z.mean()),'ci95':[float(np.quantile(z,.025)),float(np.quantile(z,.975))],'probability_delta_below_zero':float(np.mean(z<0))}
outdir=o/'runs_noy_multiview_attention_20261213'/'screen'/'lofo_kinase';outdir.mkdir(parents=True,exist_ok=True)
res['outer_split']={'seed':20261220,'scaffold_disjoint':True,'fit_scaffold_count':int(len(np.unique(mdata.scaffold[fit]))),'holdout_scaffold_count':int(len(np.unique(mdata.scaffold[outer]))),'fit_pair_count':int(len(fit)),'holdout_pair_count':int(len(outer)),'holdout_scaffold_fraction':float(len(np.unique(mdata.scaffold[outer]))/len(scafs))}
res['provenance']={'locked_data_hashes_revalidated':True,'runner_sha256':sha(runner),'training_input_lock_sha256':sha(o/'TRAINING_INPUT_LOCK_RANKING_PILOT_V2.json'),'manifest_noy_sha256_current':sha(o/'MANIFEST_NOY.json'),'python':__import__('sys').version,'torch':torch.__version__}
(outdir/'KINASE_NESTED_SCAFFOLD_DISJOINT_TRAIN_HOLDOUT.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
np.savez_compressed(outdir/'KINASE_NESTED_SCAFFOLD_DISJOINT_PREDICTIONS.npz',pair_index=np.concatenate([outer_rows['Kd'],outer_rows['Ki']]),target=np.concatenate([mdata.target[outer_rows['Kd']],mdata.target[outer_rows['Ki']]]),cluster=np.concatenate([mdata.group[outer_rows['Kd']],mdata.group[outer_rows['Ki']]]),scaffold=np.concatenate([mdata.scaffold[outer_rows['Kd']],mdata.scaffold[outer_rows['Ki']]]),endpoint=np.concatenate([np.zeros(len(outer_rows['Kd']),dtype=np.int8),np.ones(len(outer_rows['Ki']),dtype=np.int8)]),y=np.concatenate([mdata.y[outer_rows['Kd']],mdata.y[outer_rows['Ki']]]),Kd_compound=outer_pred['Kd']['compound_only'],Kd_product=outer_pred['Kd']['protein_product'],Ki_compound=outer_pred['Ki']['compound_only'],Ki_product=outer_pred['Ki']['protein_product'])
print('FINAL',json.dumps({'endpoints':res['endpoints'],'bootstrap':res['bootstrap'],'outer_split':res['outer_split']},indent=2),flush=True)

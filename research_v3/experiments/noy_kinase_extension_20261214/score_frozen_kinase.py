from pathlib import Path
import importlib.util, json, hashlib, numpy as np, torch
out=Path(r'E:\research work\GeoFuse-CPI-V3.0\research_v3\experiments\noy_kinase_extension_20261214')
runner=out/'run_noy_multiview_attention.py'
spec=importlib.util.spec_from_file_location('geofuse_kinase_runner',runner)
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.source_lock()
folder=out/'runs_noy_multiview_attention_20261213'/'screen'/'lofo_kinase'
fr=json.loads((folder/'FREEZE.json').read_text())
res=json.loads((folder/'RESULT.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert res['status']=='PREDICTIONS_FROZEN_UNSCORED'
assert res['test_labels_loaded'] is False
assert sha(folder/'FREEZE.json')==res['freeze_sha256']
assert sha(folder/'PREDICTIONS_NOY.npz')==fr['prediction_sha256']
assert fr['input_lock_sha256']==sha(out/'TRAINING_INPUT_LOCK_RANKING_PILOT_V2.json')
assert fr['seeds']==m.SEEDS and fr['split']=='lofo_kinase'
device='cuda' if torch.cuda.is_available() else 'cpu'
assert device=='cuda','GPU unavailable; refuse scoring on unexpected device'
d=m.Data('lofo_kinase',device); te=d.roles['test']
with np.load(folder/'PREDICTIONS_NOY.npz',allow_pickle=False) as z:
    assert np.array_equal(z['pair_id'],d.ids[te])
    preds={k:z[k].astype(np.float32) for k in z.files if k!='pair_id'}
assert all(np.isfinite(v).all() and len(v)==len(te) for v in preds.values())
# All freeze checks passed before this first held-family label read.
d.load_labels(te,freeze_verified=True)
metrics={}
for name,p in preds.items():
    metrics[name]={}
    for e,label in [(0,'Kd'),(1,'Ki')]:
        mask=d.endpoint[te]==e
        if mask.any(): metrics[name][label]=m.metric(d,te[mask],p[mask])
        else: metrics[name][label]=None
        if mask.any(): metrics[name][label]['validation_selected_target_macro_RMSE']=m.target_macro(d.y[te][mask],p[mask],d.target[te][mask])
np.savez_compressed(folder/'DEVELOPMENT_SCORING_LOCAL.npz',pair_id=d.ids[te],y=d.y[te],endpoint=d.endpoint[te],target=d.target[te],seq=d.seq[te],cluster=d.group[te])
report={'status':'DEVELOPMENT_ONLY_SCORED','split':'lofo_kinase','seeds':m.SEEDS,'freeze_sha256':sha(folder/'FREEZE.json'),'prediction_sha256':sha(folder/'PREDICTIONS_NOY.npz'),'scoring_sha256':sha(folder/'DEVELOPMENT_SCORING_LOCAL.npz'),'test_labels_loaded_after_verified_freeze':True,'metrics':metrics,'caveats':['This is held-family evaluation within the existing split, not prospective external validation.','Chemical scaffold overlap with training exists in the held-family set.','Per-target ranking metrics require at least five observations per sequence.']}
(folder/'EVALUATION_HELDOUT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(report,indent=2))

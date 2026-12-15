import sys,csv,numpy as np
sys.path.insert(0,r'C:\Users\J0124\GeoFuse-CPI-V3.0\inference')
from geofuse_portable_kinase import fingerprints
from geofuse_raw_kinase import Encoder
p=r'D:\GeoFuse-OpenPLBind\prepared\refined_v2\OPENPLBIND_FEATURES_EXTERNAL_AUDIT.npz'
z=np.load(p,allow_pickle=False)
fp=fingerprints(z['smiles'].astype(str).tolist())
print('MORGAN_PARITY',np.array_equal(fp.astype(np.uint8),z['morgan_binary_2048']), 'mismatch_bits',int(np.count_nonzero(fp!=z['morgan_binary_2048'])))
rows=list(csv.DictReader(open(r'D:\GeoFuse-OpenPLBind\prepared\refined_v2\OPENPLBIND_LABEL_FREE_SEQUENCES_SMILES.tsv',encoding='utf-8-sig'),delimiter='\t'))
by={r['sequence_sha256']:r['sequence'] for r in rows}
enc=Encoder(r'D:\GeoFuse-OpenPLBind\models\esm2_t33_650M_UR50D.pt')
ix=np.linspace(0,len(z['sequence_hash'])-1,5,dtype=int)
for i in ix:
 h=str(z['sequence_hash'][i]);x=enc.encode(by[h]);y=z['sequence_embeddings'][i]
 print('ESM_PARITY',i,'length',len(by[h]),'max_abs',float(np.max(np.abs(x-y))),'mean_abs',float(np.mean(np.abs(x-y))),'cos',float(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))))

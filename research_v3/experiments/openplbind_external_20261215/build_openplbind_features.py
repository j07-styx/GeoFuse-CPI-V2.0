#!/usr/bin/env python3
"""Build label-free ESM2/Morgan/FCFP features for the OpenPLBind candidate cohort.

ESM2 uses the pinned 650M model, layer 33, 1000-aa windows, 872-aa stride and
FP16 autocast on CUDA. Fingerprint provenance is explicitly recorded so it can
be reconciled with the frozen GeoFuse training feature manifest before scoring.
"""
import argparse,csv,hashlib,json,platform
from pathlib import Path
import numpy as np,torch,esm
from rdkit import Chem,rdBase
from rdkit.Chem import rdFingerprintGenerator as rdgen

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def normseq(s):return ''.join(str(s).split()).upper().translate(str.maketrans('UBZO','XXXX'))
def mol_from_smiles(s):
 m=Chem.MolFromSmiles(s)
 if m is None:
  m=Chem.MolFromSmiles(s,sanitize=False)
  if m is None:raise ValueError(f'Cannot parse CCD SMILES: {s}')
  m.UpdatePropertyCache(strict=False);Chem.GetSymmSSSR(m)
 return m
def esm_encode_unique(sequences,checkpoint,device):
 expected='ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c'
 if sha(checkpoint)!=expected:raise ValueError('ESM checkpoint hash mismatch')
 data=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
 with torch.device('meta'):model,alphabet,state=esm.pretrained._load_model_and_alphabet_core_v2(data)
 report=model.load_state_dict(state,strict=False,assign=True)
 assert not report.unexpected_keys and set(report.missing_keys)<={'contact_head.regression.weight','contact_head.regression.bias'},report
 # Contact regression is intentionally unused (return_contacts=False); materialize zero parameters for CUDA transfer.
 if model.contact_head.regression.weight.is_meta:
  model.contact_head.regression.weight=torch.nn.Parameter(torch.zeros((1,660),dtype=torch.float32))
 if model.contact_head.regression.bias.is_meta:
  model.contact_head.regression.bias=torch.nn.Parameter(torch.zeros((1,),dtype=torch.float32))
 assert all(not v.is_meta for _,v in model.named_parameters())
 assert all(not v.is_meta for _,v in model.named_buffers())
 model.eval().to(device);convert=alphabet.get_batch_converter()
 del state,data
 lengths=np.asarray([len(s) for s in sequences],dtype=np.int32)
 sums=np.zeros((len(sequences),1280),dtype=np.float32);windows=0
 torch.backends.cuda.matmul.allow_tf32=False
 for sid,s in enumerate(sequences):
  counts=np.zeros(len(s),dtype=np.int16)
  tasks=[]
  for lo in range(0,len(s),872):
   hi=min(lo+1000,len(s));counts[lo:hi]+=1;tasks.append((lo,hi,s[lo:hi]))
   if hi==len(s):break
  for lo,hi,chunk in tasks:
   _,_,tokens=convert([('query',chunk)]);tokens=tokens.to(device)
   with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16):
    reps=model(tokens,repr_layers=[33],return_contacts=False)['representations'][33].float()[0,1:1+len(chunk)]
   weights=torch.as_tensor(1.0/counts[lo:hi],dtype=torch.float32,device=device)
   sums[sid]+=(reps*weights[:,None]).sum(0).cpu().numpy();windows+=1
  if (sid+1)%25==0 or sid+1==len(sequences):print('ESM_SEQUENCES',sid+1,len(sequences),'WINDOWS',windows,flush=True)
 return (sums/lengths[:,None]).astype(np.float32),windows
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--esm-checkpoint',required=True);ap.add_argument('--output',required=True);ap.add_argument('--device',default='cuda',choices=['cuda','cpu']);a=ap.parse_args()
 if a.device=='cuda' and not torch.cuda.is_available():raise SystemExit('CUDA requested but unavailable')
 rows=[]
 with Path(a.input).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f,delimiter='\t'))
 if len(rows)!=727:raise SystemExit('Expected 727 label-free OpenPLBind rows')
 for r in rows:
  if r['sequence_status']!='ok' or not r['sequence'] or not r['canonical_smiles']:raise ValueError(f"Unresolved input {r['pdb_id']}")
  if normseq(r['sequence'])!=r['sequence']:raise ValueError(f"Non-normalized sequence {r['pdb_id']}")
 # Deduplicate in deterministic hash order.
 seq_by_hash={r['sequence_sha256']:r['sequence'] for r in rows}
 seq_hashes=sorted(seq_by_hash);sequences=[seq_by_hash[h] for h in seq_hashes];seq_map={h:i for i,h in enumerate(seq_hashes)}
 smiles=sorted({r['canonical_smiles'] for r in rows});smi_map={s:i for i,s in enumerate(smiles)}
 device=torch.device(a.device);torch.set_num_threads(4)
 print('INPUT_ROWS',len(rows),'UNIQUE_SEQUENCES',len(sequences),'UNIQUE_SMILES',len(smiles),'DEVICE',device,flush=True)
 emb,windows=esm_encode_unique(sequences,a.esm_checkpoint,device)
 morgan_gen=rdgen.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
 fcfp_gen=rdgen.GetMorganGenerator(radius=2,fpSize=2048,atomInvariantsGenerator=rdgen.GetMorganFeatureAtomInvGen(),includeChirality=False)
 morgan=np.zeros((len(smiles),2048),dtype=np.uint8);fcfp=np.zeros((len(smiles),2048),dtype=np.uint32)
 for i,s in enumerate(smiles):
  mol=mol_from_smiles(s)
  morgan[i]=morgan_gen.GetFingerprintAsNumPy(mol)
  fcfp[i]=fcfp_gen.GetCountFingerprintAsNumPy(mol)
  if (i+1)%100==0 or i+1==len(smiles):print('FINGERPRINTS',i+1,len(smiles),flush=True)
 pair_seq=np.asarray([seq_map[r['sequence_sha256']] for r in rows],dtype=np.int32)
 pair_smi=np.asarray([smi_map[r['canonical_smiles']] for r in rows],dtype=np.int32)
 eligible=np.asarray([r['pre_freeze_exposure_seed']!='true' and r['sdf_mismatch_class']!='connectivity_or_bond_order' for r in rows],dtype=bool)
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(out,pdb_id=np.asarray([r['pdb_id'] for r in rows],dtype=str),sequence_hash=np.asarray(seq_hashes,dtype=str),
  sequence_embeddings=emb,sequence_index=pair_seq,smiles=np.asarray(smiles,dtype=str),smiles_index=pair_smi,
  morgan_binary_2048=morgan,fcfp_count_2048=fcfp,initial_primary_eligible=eligible,
  pre_freeze_exposure_seed=np.asarray([r['pre_freeze_exposure_seed']=='true' for r in rows]),
  chemistry_review_required=np.asarray([r['sdf_mismatch_class']=='connectivity_or_bond_order' for r in rows]))
 meta={'status':'LABEL_FREE_FEATURES_BUILT_PROVISIONAL','rows':len(rows),'unique_sequences':len(sequences),'unique_smiles':len(smiles),
  'esm_model':'ESM-2 650M UR50D','esm_layer':33,'esm_hidden_dim':1280,'esm_window':1000,'esm_stride':872,'esm_batch_size':1,
  'esm_autocast':'float16 on CUDA','esm_checkpoint_sha256':sha(a.esm_checkpoint),'esm_windows':windows,
  'morgan':{'radius':2,'fp_size':2048,'include_chirality':True,'dtype':'uint8'},
  'fcfp':{'radius':2,'fp_size':2048,'atom_invariants':'RDKit Morgan feature atom invariants','include_chirality':False,'representation':'folded count fingerprint','dtype':'uint32'},
  'rdkit_version':rdBase.rdkitVersion,'torch_version':torch.__version__,'device':torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu',
  'input_sha256':sha(a.input),'output_sha256':sha(out),'exposure_seed_count':int(sum(r['pre_freeze_exposure_seed']=='true' for r in rows)),
  'chemistry_review_required_count':int(sum(r['sdf_mismatch_class']=='connectivity_or_bond_order' for r in rows)),
  'initial_primary_eligible_count':int(eligible.sum()),'affinity_columns_read':False,
  'provenance_caveat':'The ESM2 model/layer/windowing and Morgan configuration are explicit. FCFP configuration is a provisional RDKit feature-invariant implementation and must be matched to the frozen training FEAT/MANIFEST.json before any GeoFuse Noy checkpoint scoring.'}
 out.with_suffix('.manifest.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(meta,indent=2))
if __name__=='__main__':main()



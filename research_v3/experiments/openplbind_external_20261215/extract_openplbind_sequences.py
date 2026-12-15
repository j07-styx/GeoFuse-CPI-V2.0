#!/usr/bin/env python3
"""Recover label-free protein sequences and ligand SMILES for OpenPLBind.

Uses the PDBe molecules endpoint to obtain entity sequences and chain mapping.
Only consumes the sanitized structure index; never opens affinity labels.
"""
import argparse,csv,hashlib,json,re,urllib.request
from pathlib import Path
from rdkit import Chem

API='https://www.ebi.ac.uk/pdbe/api/pdb/entry/molecules/'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read_tsv(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def normseq(s):
 s=''.join((s or '').split()).upper().replace('-','').replace('*','')
 return s.translate(str.maketrans('UBZO','XXXX'))
def canon_smiles(s):
 if not s:return None
 m=Chem.MolFromSmiles(s)
 if m is None:
  m=Chem.MolFromSmiles(s,sanitize=False)
  if m is None:return None
  m.UpdatePropertyCache(strict=False);Chem.GetSymmSSSR(m)
 return Chem.MolToSmiles(m,isomericSmiles=True)
def fetch_batch(ids):
 body=','.join(x.lower() for x in ids).encode()
 req=urllib.request.Request(API,data=body,headers={'Content-Type':'text/plain','Accept':'application/json','User-Agent':'GeoFuse-CPI-OpenPLBind-audit/1.0'})
 with urllib.request.urlopen(req,timeout=180) as r:return r.read()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--inputs',required=True);ap.add_argument('--output',required=True);ap.add_argument('--batch-size',type=int,default=500);a=ap.parse_args()
 rows=read_tsv(a.inputs); ids=[r['pdb_id'] for r in rows]
 if len(ids)!=727 or len(set(ids))!=727:raise SystemExit('Expected 727 unique PDB IDs')
 if not 1<=a.batch_size<=1000:raise SystemExit('PDBe batch size must be 1..1000')
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True); all_data={};batch_hashes=[]
 for i in range(0,len(ids),a.batch_size):
  batch=ids[i:i+a.batch_size];raw=fetch_batch(batch);batch_hashes.append(hashlib.sha256(raw).hexdigest())
  data=json.loads(raw)
  for pid in batch:
   key=pid.lower()
   if key in data:all_data[pid]=data[key]
   elif pid in data:all_data[pid]=data[pid]
  print('PDBe_BATCH',i//a.batch_size+1,'entries',len(batch),'returned',sum(pid in all_data for pid in batch),flush=True)
 seqrows=[];summary={'records':len(rows),'pdbe_entries_returned':len(all_data),'sequence_resolved':0,'chain_ambiguous':0,'sequence_missing':0,'smiles_resolved':0,'smiles_missing':0,'sdf_smiles_match':0,'sdf_smiles_mismatch':0,'sdf_stereo_only_mismatch':0,'sdf_connectivity_mismatch':0,'sdf_invalid':0,'sdf_missing':0}
 for r in rows:
  pid=r['pdb_id']; chain=r['chain_id']; ents=all_data.get(pid,[])
  cand=[e for e in ents if e.get('molecule_type')=='polypeptide(L)' and chain in e.get('in_chains',[])]
  # Prefer the entity whose descriptive name best agrees with the curated target name.
  target_tokens=set(re.findall(r'[a-z0-9]+',r['protein_name'].lower()))
  def score(e):
   name=' '.join(e.get('molecule_name',[]))+ ' '+str(e.get('synonym',''))
   toks=set(re.findall(r'[a-z0-9]+',name.lower()))
   return len(target_tokens & toks)
  cand=sorted(cand,key=score,reverse=True)
  status='ok';entity=None;sequence='';pdb_sequence=''
  if len(cand)==1:entity=cand[0]
  elif len(cand)>1 and score(cand[0])>score(cand[1]):entity=cand[0]
  elif len(cand)>1:status='ambiguous_chain_entity';summary['chain_ambiguous']+=1;summary['sequence_missing']+=1
  else:status='no_chain_entity';summary['sequence_missing']+=1
  if entity:
   rawseq=entity.get('sequence') or entity.get('pdb_sequence') or ''
   sequence=normseq(rawseq);pdb_sequence=normseq(entity.get('pdb_sequence') or '')
   if not sequence:status='empty_sequence';summary['sequence_missing']+=1
   elif set(sequence)-set('ACDEFGHIKLMNPQRSTVWYX'):status='unsupported_sequence_letters';summary['sequence_missing']+=1
   elif len(sequence)>2048:status='sequence_over_2048';summary['sequence_missing']+=1
   else:summary['sequence_resolved']+=1
  meta_path=Path(a.inputs).parent/r['metadata_json']
  meta=json.loads(meta_path.read_text(encoding='utf-8'))
  comp=meta.get('component_metadata',{});smiles=canon_smiles(comp.get('smiles',''))
  if smiles:summary['smiles_resolved']+=1
  else:summary['smiles_missing']+=1
  sdf_status='missing';sdf_smiles='';mismatch_class='no_sdf'
  if r.get('ligand_sdf'):
   sdf_path=Path(a.inputs).parent/r['ligand_sdf']
   mols=Chem.SDMolSupplier(str(sdf_path),removeHs=True,sanitize=True)
   mol=next((m for m in mols if m is not None),None)
   if mol is None:
    mols=Chem.SDMolSupplier(str(sdf_path),removeHs=True,sanitize=False)
    mol=next((m for m in mols if m is not None),None)
   if mol:
    mol.UpdatePropertyCache(strict=False);Chem.GetSymmSSSR(mol)
    sdf_smiles=Chem.MolToSmiles(mol,isomericSmiles=True);sdf_status='ok';mismatch_class='none'
    if smiles and sdf_smiles==smiles:summary['sdf_smiles_match']+=1
    elif smiles:
     summary['sdf_smiles_mismatch']+=1
     ccd=Chem.MolFromSmiles(smiles)
     if ccd is None:ccd=Chem.MolFromSmiles(smiles,sanitize=False);ccd.UpdatePropertyCache(strict=False);Chem.GetSymmSSSR(ccd)
     if Chem.MolToSmiles(ccd,isomericSmiles=False)==Chem.MolToSmiles(mol,isomericSmiles=False):
      mismatch_class='stereo_only';summary['sdf_stereo_only_mismatch']+=1
     else:mismatch_class='connectivity_or_bond_order';summary['sdf_connectivity_mismatch']+=1
     sdf_status='ccd_sdf_mismatch'
   else:sdf_status='invalid_sdf';mismatch_class='invalid_sdf';summary['sdf_invalid']+=1
  else:summary['sdf_missing']+=1;mismatch_class='no_sdf'
  source=entity.get('source',[{}])[0] if entity and entity.get('source') else {}
  seqrows.append({'pdb_id':pid,'pre_freeze_exposure_seed':r['pre_freeze_exposure_seed'],'sequence_status':status,
   'entity_id':entity.get('entity_id','') if entity else '', 'molecule_name':' | '.join(entity.get('molecule_name',[])) if entity else '',
   'entity_chains':','.join(entity.get('in_chains',[])) if entity else '', 'selected_chain_id':chain,
   'organism':' | '.join([str(source.get('organism_scientific_name',''))]) if entity else '',
   'sequence':sequence,'sequence_length':len(sequence),'pdb_sequence':pdb_sequence,'pdb_sequence_length':len(pdb_sequence),
   'sequence_sha256':hashlib.sha256(sequence.encode()).hexdigest() if sequence else '',
   'component_id':comp.get('comp_id',''),'canonical_smiles':smiles or '',
   'sdf_smiles':sdf_smiles,'sdf_status':sdf_status,'sdf_mismatch_class':mismatch_class,'smiles_status':'ok' if smiles else 'missing'})
 index=out/'OPENPLBIND_LABEL_FREE_SEQUENCES_SMILES.tsv'
 with index.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(seqrows[0]),delimiter='\t');w.writeheader();w.writerows(seqrows)
 summary.update({'pdbe_api':API,'batch_size':a.batch_size,'batch_response_sha256':batch_hashes,
  'input_index_sha256':sha(a.inputs),'output_sha256':sha(index),'affinity_columns_read':False,
  'note':'Sequence is the PDBe polymer-entity sequence selected by the curated author chain ID. Rows with ambiguous/no chain entity, invalid sequence or CCD/SDF disagreement require review before model input freeze.'})
 (out/'SEQUENCE_SMILES_PREPARATION_MANIFEST.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()




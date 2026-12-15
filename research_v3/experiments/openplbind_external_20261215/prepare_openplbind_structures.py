#!/usr/bin/env python3
"""Prepare a label-free OpenPLBind Refined Set structure subset.

Only reads sample identity, provenance and structural fields. Affinity columns
are never selected. Raw per-entry metadata is sanitized before writing because
the source metadata also contains activity_measurements.
"""
import argparse, csv, hashlib, json, zipfile
from pathlib import Path, PurePosixPath

EXPECTED_ARCHIVE_SHA256='d0841c3b844ec03820cda81b9c4fdc861e6e243523e1105244917cec30441e97'
EXPOSURE_SEEDS={'3IX2','5SB8','5SB9','5SBA','5SBB','5SBC','5SBD','5UMB','6LD0','6LDB'}
SAFE_METADATA_KEYS=('pdb_id','release_class','selection','target','focal_ligand','component_metadata','coordinate_policy','files','counts','provenance')
def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()
def selected_tsv(path,columns):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f,delimiter='\t'); header=next(reader)
        positions={name:header.index(name) for name in columns}
        return [{name:row[pos] for name,pos in positions.items()} for row in reader]
def safe_rel(value):
    p=PurePosixPath((value or '').replace('\\','/'))
    if not value or p.is_absolute() or '..' in p.parts or not p.parts:
        raise ValueError(f'Unsafe or empty archive path: {value!r}')
    return str(p)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',required=True); ap.add_argument('--refined',required=True)
    ap.add_argument('--structure-index',required=True); ap.add_argument('--archive',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--skip-archive-hash',action='store_true',help='Only for local fixture tests; never use for real benchmark preparation.')
    a=ap.parse_args(); archive=Path(a.archive); actual=sha256(archive)
    if not a.skip_archive_hash and actual!=EXPECTED_ARCHIVE_SHA256: raise SystemExit(f'Archive SHA-256 mismatch: {actual}')
    ids=[r['pdb_id'].strip() for r in selected_tsv(a.refined,['pdb_id'])]
    if len(ids)!=727 or len(set(ids))!=727: raise SystemExit('Expected exactly 727 unique refined PDB IDs')
    wanted=set(ids)
    fields=['pdb_id','release_class','protein_name','species','construct','mutation','focal_ligand','focal_component_ids','assay_type','assay_context','selection_status','protein_pdb','pocket_pdb','ligand_sdf','ligand_cif','source_structure_metadata']
    records=[r for r in selected_tsv(a.manifest,fields) if r['pdb_id'] in wanted]
    if len(records)!=727 or {r['pdb_id'] for r in records}!=wanted: raise SystemExit('Manifest/refined-set ID mismatch')
    ixfields=['pdb_id','status','selection_status','component_key','chain_id','asym_id','residue_number']
    index={r['pdb_id']:r for r in selected_tsv(a.structure_index,ixfields) if r['pdb_id'] in wanted}
    if len(index)!=727: raise SystemExit('Structure index missing refined PDB IDs')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); rows=[]; extracted={}
    with zipfile.ZipFile(archive) as z:
        members=set(z.namelist())
        for r in sorted(records,key=lambda x:x['pdb_id']):
            pid=r['pdb_id']; ix=index[pid]; components=json.loads(r['focal_component_ids'])
            if ix['component_key'] not in components: raise ValueError(f'{pid}: selected ligand component mismatch')
            allowed=('selected_single_instance','selected_maximum_protein_burial','selected_burial_tie')
            if ix['status']!='success' or ix['selection_status'] not in allowed: raise ValueError(f'{pid}: structure-index selection is not successful')
            paths={k:safe_rel(r[k]) for k in ('protein_pdb','ligand_cif','pocket_pdb')}
            paths['protein_cif']=safe_rel(r['protein_pdb'].replace('_protein.pdb','_protein.cif'))
            if r['ligand_sdf']: paths['ligand_sdf']=safe_rel(r['ligand_sdf'])
            for kind,rel in paths.items():
                if rel not in members: raise FileNotFoundError(f'{pid} {kind}: archive member missing: {rel}')
                target=out/'structures'/pid/Path(rel).name; target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():
                    with z.open(rel) as src,target.open('wb') as dst:
                        while True:
                            block=src.read(1<<20)
                            if not block: break
                            dst.write(block)
                extracted[str(target.relative_to(out)).replace('\\','/')]=sha256(target)
            # Source metadata includes affinity values; write only an explicit allowlist.
            meta_path=safe_rel(r['source_structure_metadata'])
            if meta_path not in members: raise FileNotFoundError(f'{pid}: metadata missing: {meta_path}')
            raw_meta=json.loads(z.read(meta_path))
            safe_meta={k:raw_meta[k] for k in SAFE_METADATA_KEYS if k in raw_meta}
            if 'activity_measurements' in safe_meta: raise AssertionError('Affinity metadata leaked into allowlist')
            meta_target=out/'structures'/pid/(pid+'_metadata_label_free.json')
            meta_target.write_text(json.dumps(safe_meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
            extracted[str(meta_target.relative_to(out)).replace('\\','/')]=sha256(meta_target)
            rows.append({
              'pdb_id':pid,'pre_freeze_exposure_seed':str(pid in EXPOSURE_SEEDS).lower(),
              'release_class':r['release_class'],'protein_name':r['protein_name'],'species':r['species'],
              'construct':r['construct'],'mutation':r['mutation'],'focal_ligand':r['focal_ligand'],
              'focal_component_ids':r['focal_component_ids'],'assay_type':r['assay_type'],
              'assay_context':r['assay_context'],'selection_status':r['selection_status'],
              'chain_id':ix['chain_id'],'asym_id':ix['asym_id'],'ligand_residue_number':ix['residue_number'],
              'protein_pdb':'structures/'+pid+'/'+Path(paths['protein_pdb']).name,
              'protein_cif':'structures/'+pid+'/'+Path(paths['protein_cif']).name,
              'ligand_sdf':('structures/'+pid+'/'+Path(paths['ligand_sdf']).name) if 'ligand_sdf' in paths else '',
              'ligand_cif':'structures/'+pid+'/'+Path(paths['ligand_cif']).name,
              'pocket_pdb':'structures/'+pid+'/'+Path(paths['pocket_pdb']).name,
              'metadata_json':'structures/'+pid+'/'+meta_target.name})
    index_path=out/'external_inputs_label_free.tsv'
    with index_path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t'); w.writeheader(); w.writerows(rows)
    record={'status':'STRUCTURE_SUBSET_PREPARED_LABEL_FREE','dataset':'OpenPLBind Refined Set v2','rows':len(rows),
      'pdb_ids_sha256':hashlib.sha256(('\n'.join(sorted(ids))+'\n').encode()).hexdigest(),
      'archive_sha256':actual,'refined_tsv_sha256':sha256(a.refined),'structure_index_sha256':sha256(a.structure_index),
      'manifest_sha256':sha256(a.manifest),'extracted_file_count':len(extracted),'extracted_files_sha256':extracted,
      'raw_activity_metadata_extracted':False,'affinity_columns_read':False,'affinity_values_written':False,
      'pre_freeze_exposure_seed_ids':sorted(EXPOSURE_SEEDS),'pre_freeze_exposure_seed_count':len(EXPOSURE_SEEDS),
      'note':'Label-free structural inputs only. Raw source metadata was sanitized to exclude activity_measurements. Exclude exposure seeds and their homology clusters from confirmatory evaluation.'}
    (out/'PREPARATION_MANIFEST.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k!='extracted_files_sha256'},indent=2))
if __name__=='__main__': main()




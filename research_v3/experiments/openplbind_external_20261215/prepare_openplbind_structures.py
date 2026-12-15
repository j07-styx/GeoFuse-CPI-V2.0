#!/usr/bin/env python3
"""Prepare a label-free OpenPLBind Refined Set structure subset.

Only reads sample identity, provenance and structure-path fields. It does not
read affinity values or create numerical labels. The external labels must remain
sealed until predictions are frozen.
"""
import argparse, csv, hashlib, json, os, re, zipfile
from pathlib import Path, PurePosixPath

EXPECTED_ARCHIVE_SHA256 = 'd0841c3b844ec03820cda81b9c4fdc861e6e243523e1105244917cec30441e97'
def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20), b''): h.update(block)
    return h.hexdigest()
def selected_tsv(path, columns):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f,delimiter='\t')
        header=next(reader)
        positions={name:header.index(name) for name in columns}
        return [{name:row[pos] for name,pos in positions.items()} for row in reader]
def safe_rel(value):
    p=PurePosixPath((value or '').replace('\\','/'))
    if not value or p.is_absolute() or '..' in p.parts or not p.parts:
        raise ValueError(f'Unsafe or empty archive path: {value!r}')
    return str(p)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',required=True)
    ap.add_argument('--refined',required=True)
    ap.add_argument('--structure-index',required=True)
    ap.add_argument('--archive',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--skip-archive-hash',action='store_true',help='Only for local fixture tests; never use for real benchmark preparation.')
    a=ap.parse_args()
    archive=Path(a.archive)
    actual=sha256(archive)
    if not a.skip_archive_hash and actual != EXPECTED_ARCHIVE_SHA256:
        raise SystemExit(f'Archive SHA-256 mismatch: {actual}')
    refined=selected_tsv(a.refined,['pdb_id']); ids=[r['pdb_id'].strip() for r in refined]
    if len(ids)!=727 or len(set(ids))!=727: raise SystemExit('Expected exactly 727 unique refined PDB IDs')
    wanted=set(ids)
    # Read only structural/provenance columns; deliberately exclude every affinity/value column.
    fields=['pdb_id','release_class','protein_name','species','construct','mutation','focal_ligand','focal_component_ids','assay_type','assay_context','selection_status','protein_pdb','pocket_pdb','ligand_sdf','source_structure_metadata']
    records=[r for r in selected_tsv(a.manifest,fields) if r['pdb_id'] in wanted]
    if len(records)!=727 or {r['pdb_id'] for r in records}!=wanted: raise SystemExit('Manifest/refined-set ID mismatch')
    index={r['pdb_id']:r for r in selected_tsv(a.structure_index,['pdb_id','status','selection_status','component_key','chain_id','asym_id','residue_number']) if r['pdb_id'] in wanted}
    if len(index)!=727: raise SystemExit('Structure index missing refined PDB IDs')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    rows=[]; extracted={}
    with zipfile.ZipFile(archive) as z:
        members=set(z.namelist())
        for r in sorted(records,key=lambda x:x['pdb_id']):
            pid=r['pdb_id']; ix=index[pid]
            components=json.loads(r['focal_component_ids'])
            if ix['component_key'] not in components: raise ValueError(f'{pid}: selected structure ligand component does not match activity manifest')
            if ix['status']!='success' or ix['selection_status'] not in ('selected_single_instance','selected_maximum_protein_burial'): raise ValueError(f'{pid}: structure-index selection is not successful')
            paths={k:safe_rel(r[k]) for k in ('protein_pdb','ligand_sdf','source_structure_metadata')}
            # Preserve pocket coordinates as an optional, label-free audit artifact.
            paths['pocket_pdb']=safe_rel(r['pocket_pdb'])
            for kind,rel in paths.items():
                if rel not in members: raise FileNotFoundError(f'{pid} {kind}: archive member missing: {rel}')
                target=out/'structures'/pid/Path(rel).name
                target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():
                    with z.open(rel) as src, target.open('wb') as dst:
                        while True:
                            b=src.read(1<<20)
                            if not b: break
                            dst.write(b)
                extracted[str(target.relative_to(out)).replace('\\','/')]=sha256(target)
            rows.append({
              'pdb_id':pid,'release_class':r['release_class'],'protein_name':r['protein_name'],
              'species':r['species'],'construct':r['construct'],'mutation':r['mutation'],
              'focal_ligand':r['focal_ligand'],'focal_component_ids':r['focal_component_ids'],
              'assay_type':r['assay_type'],'assay_context':r['assay_context'],
              'selection_status':r['selection_status'],'chain_id':ix['chain_id'],
              'asym_id':ix['asym_id'],'ligand_residue_number':ix['residue_number'],
              'protein_pdb':'structures/'+pid+'/'+Path(paths['protein_pdb']).name,
              'ligand_sdf':'structures/'+pid+'/'+Path(paths['ligand_sdf']).name,
              'pocket_pdb':'structures/'+pid+'/'+Path(paths['pocket_pdb']).name,
              'metadata_json':'structures/'+pid+'/'+Path(paths['source_structure_metadata']).name
            })
    index_path=out/'external_inputs_label_free.tsv'
    with index_path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
    record={'status':'STRUCTURE_SUBSET_PREPARED_LABEL_FREE','dataset':'OpenPLBind Refined Set v2',
      'rows':len(rows),'pdb_ids_sha256':hashlib.sha256(('\n'.join(sorted(ids))+'\n').encode()).hexdigest(),
      'archive_sha256':actual,'refined_tsv_sha256':sha256(a.refined),'structure_index_sha256':sha256(a.structure_index),
      'manifest_sha256':sha256(a.manifest),'extracted_file_count':len(extracted),'extracted_files_sha256':extracted,
      'label_columns_read':False,'affinity_values_written':False,
      'note':'This is a label-free structural input package. Do not open external affinity values until prediction files and their hashes are frozen.'}
    (out/'PREPARATION_MANIFEST.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k!='extracted_files_sha256'},indent=2))
if __name__=='__main__': main()




#!/usr/bin/env python3
import argparse, collections, csv, hashlib, json, statistics
from pathlib import Path

def read_tsv(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))
def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''): h.update(block)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--refined', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--retrieved-date', default='2026-12-15')
    a=ap.parse_args()
    manifest=read_tsv(a.manifest); refined=read_tsv(a.refined)
    by_pdb={r['pdb_id']:r for r in manifest}
    assert len(manifest)==4039 and len(by_pdb)==4039, 'Unexpected manifest size or duplicate PDB IDs'
    assert len(refined)==727 and len({r['pdb_id'] for r in refined})==727, 'Unexpected refined-set size or duplicate PDB IDs'
    assert set(r['pdb_id'] for r in refined) <= set(by_pdb), 'Refined IDs missing from full manifest'
    joined=[(r,by_pdb[r['pdb_id']]) for r in refined]
    metric_counts=collections.Counter(r['primary_metric'] for r,_ in joined)
    assay=collections.Counter((r['primary_metric'],m.get('assay_type','')) for r,m in joined)
    species=collections.Counter(m.get('species','') for _,m in joined)
    targets_by_metric={}; resolution_by_metric={}
    for metric in ('Kd','Ki'):
        rows=[(r,m) for r,m in joined if r['primary_metric']==metric]
        tg=collections.Counter((m.get('protein_name',''),m.get('species','')) for _,m in rows)
        vals=[float(r['resolution']) for r,_ in rows if r.get('resolution')]
        targets_by_metric[metric]={'targets_with_at_least_2_records':sum(n>=2 for n in tg.values()),'targets_with_at_least_3_records':sum(n>=3 for n in tg.values()),'max_records_per_name_species_group':max(tg.values())}
        resolution_by_metric[metric]={'median_angstrom':statistics.median(vals),'min_angstrom':min(vals),'max_angstrom':max(vals)}
    assert metric_counts=={'Kd':518,'Ki':209}, f'Unexpected endpoint counts: {metric_counts}'
    assert all(r['qualifier']=='=' and r['combined_status']=='pass' for r in refined), 'Refined records failed exact-value/pass check'
    result={
      'status':'EXTERNAL_DATASET_CANDIDATE_QUALIFIED_FOR_OVERLAP_AUDIT_NOT_YET_MODEL_VALIDATED',
      'dataset':'OpenPLBind 2021+ v2','retrieved_date':a.retrieved_date,'source_url':'https://scinetics.ai/OpenPLBind/',
      'downloaded_files':{Path(a.manifest).name:{'bytes':Path(a.manifest).stat().st_size,'sha256':sha256(a.manifest)},Path(a.refined).name:{'bytes':Path(a.refined).stat().st_size,'sha256':sha256(a.refined)}},
      'verified_counts':{'manifest_records':len(manifest),'manifest_metric_counts':dict(collections.Counter(r['primary_metric'] for r in manifest)),'refined_records':len(refined),'refined_metric_counts':dict(metric_counts),'unique_pdb_ids':len(set(r['pdb_id'] for r in refined)),'unique_protein_name_species_groups':len(set((m.get('protein_name',''),m.get('species','')) for _,m in joined)),'unique_species_strings_including_missing_token':len(species),'species_missing_or_unspecified_token_Na':species.get('Na',0),'unique_focal_component_ids':len(set(r['component_key'] for r in refined)),'assay_type_by_metric':{metric:{kind:n for (met,kind),n in assay.items() if met==metric} for metric in ('Kd','Ki')},'target_name_species_support':targets_by_metric,'median_xray_resolution_angstrom':{k:v['median_angstrom'] for k,v in resolution_by_metric.items()}},
      'resolution_detail':resolution_by_metric,
      'refined_set_source_criteria':{'experimental_method':'X-ray diffraction','resolution_angstrom_max_inclusive':2.5,'r_factor_max_exclusive':0.25,'ligand':'non-covalent, non-polymer, allowed elements, molecular weight <1000 Da','protein_buried_ligand_fraction_min':0.15,'affinity':'exact Kd or Ki between 1 pM and 10 mM','additional':'no detected completeness, non-standard-residue, steric-clash or multiple-site violation'},
      'limitations':['Exact pair overlap against GeoFuse BindingDB training rows is not yet evaluated.','Protein sequences and canonical ligand SMILES must be resolved from structures before model input construction.','Current workstation session does not have the frozen training table, model checkpoint, fingerprint cache or ESM2 feature volume mounted; no external inference has run.','Protein-name/species groups are not sequence clusters; aliases and missing species labels can fragment or merge target counts.','Kd is nearly all direct-binding assay data; Ki is predominantly biochemical-inhibition data. Preserve assay context and analyze endpoints separately.','OpenPLBind uses first-deposited-model coordinates and does not apply biological assembly expansion, structure repair or protonation.'],
      'next_gates':['Restore frozen GeoFuse research data volume and verify source-lock hashes.','Extract focal protein sequences and canonical ligand SMILES from OpenPLBind structures.','Deduplicate exact compound-target pairs and exclude training-overlapping homology clusters before scoring.','Freeze eligible Kd and Ki rows separately and verify independent target/cluster support.','Generate ESM2 and Morgan/FCFP features using the frozen pipeline.','Run compound-only and protein-conditioned models without external-label tuning; report target-macro RMSE, calibration, ranking and paired hierarchical uncertainty.'],
      'interpretation':'OpenPLBind is a promising post-2020 structure-linked external benchmark candidate with 727 high-quality exact Kd/Ki records. It is not yet an independent GeoFuse test set because overlap has not been checked and predictions have not been generated.'
    }
    Path(a.output).write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(result['verified_counts'],indent=2,ensure_ascii=False))
    print('MANIFEST_SHA256',sha256(a.manifest),'REFINED_SHA256',sha256(a.refined))
if __name__=='__main__': main()

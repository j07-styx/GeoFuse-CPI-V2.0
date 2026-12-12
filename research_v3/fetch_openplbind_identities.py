#!/usr/bin/env python3
"""Fetch label-blind protein-chain and CCD ligand identities for OpenPLBind Refined Set v2."""
from __future__ import annotations
import argparse,csv,hashlib,json,time,re,urllib.request,urllib.error
from pathlib import Path
import pandas as pd
from rdkit import Chem,rdBase
from rdkit.Chem import inchi

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"external_data"/"openplbind_v2"
BASE_FASTA="https://www.rcsb.org/fasta/entry/{}"
BASE_CCD="https://files.rcsb.org/ligands/download/{}_ideal.sdf"

def sha_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def fetch(url,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.stat().st_size:return path.read_bytes()
    req=urllib.request.Request(url,headers={"User-Agent":"GeoFuse-CPI research identity audit/1.0"})
    with urllib.request.urlopen(req,timeout=45) as response: data=response.read()
    path.write_bytes(data)
    return data

def parse_fasta(text):
    rows=[];header=None;parts=[]
    for line in text.splitlines():
        line=line.strip()
        if not line:continue
        if line.startswith(">"):
            if header is not None:rows.append((header,"".join(parts)))
            header=line[1:];parts=[]
        else:parts.append(line)
    if header is not None:rows.append((header,"".join(parts)))
    out=[]
    for header,seq in rows:
        seq="".join(seq.split()).upper().translate(str.maketrans({"U":"X","B":"X","Z":"X","O":"X"}))
        fields=header.split("|")
        chain_field=fields[1].strip() if len(fields)>1 else ""
        chain_field=chain_field.replace("Chains ","").replace("Chain ","")
        chain_ids=[];auth_chain_ids=[]
        for token in chain_field.split(","):
            token=token.strip()
            match=re.fullmatch(r"([^\[]+?)(?:\[auth\s+([^\]]+)\])?",token)
            if not match: continue
            label_id=match.group(1).strip();auth_id=(match.group(2) or "").strip()
            if label_id: chain_ids.append(label_id)
            if auth_id: auth_chain_ids.append(auth_id)
        if seq:out.append({"header":header,"chain_ids":chain_ids,"auth_chain_ids":auth_chain_ids,"sequence":seq,"sequence_sha256":hashlib.sha256(seq.encode()).hexdigest()})
    return out

def ligand_identity(sdf_bytes):
    text=sdf_bytes.decode("utf-8",errors="replace")
    mol=Chem.MolFromMolBlock(text,removeHs=True,sanitize=True)
    if mol is None:return {"ligand_parse_status":"FAILED","isomeric_smiles":"","inchi_key":""}
    smi=Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True)
    try:key=inchi.MolToInchiKey(mol)
    except Exception:key=""
    return {"ligand_parse_status":"OK","isomeric_smiles":smi,"inchi_key":key}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit",type=int,default=0,help="Optional small smoke subset; 0 means all refined records")
    ap.add_argument("--delay",type=float,default=0.08,help="Seconds between remote fetches")
    ap.add_argument("--output",type=Path,default=DATA/"openplbind_refined_identities.csv.gz")
    args=ap.parse_args()
    refined=DATA/"OpenPLBind_refined_set_v2.tsv";manifest=DATA/"training_manifest.tsv";index=DATA/"structure_index.tsv"
    for p in (refined,manifest,index):
        if not p.is_file():raise FileNotFoundError(p)
    # Read only identity/structure-selection fields. Numeric affinity columns are deliberately excluded.
    r=pd.read_csv(refined,sep="\t",usecols=["pdb_id","component_key","formula","molecular_weight","experimental_method","resolution","r_factor","protein_buried_fraction"],dtype=str)
    m=pd.read_csv(manifest,sep="\t",usecols=["pdb_id","protein_name","species","construct","mutation","focal_ligand","focal_component_ids","source_structure_metadata","label_kind","protein_pdb","ligand_sdf"],dtype=str)
    ix=pd.read_csv(index,sep="\t",usecols=["pdb_id","component_key","chain_id","asym_id","residue_number","selection_status","ligand_sdf"],dtype=str)
    if not r.pdb_id.is_unique:raise RuntimeError("Refined set is not one row per PDB entry")
    frame=r.merge(m,on="pdb_id",how="left",validate="one_to_one")
    if frame.protein_name.isna().any():raise RuntimeError("Manifest missing refined PDB IDs")
    # Keep the selected ligand component instance from the structure index when available.
    selected=ix[ix.component_key.isin(r.component_key.astype(str))].copy()
    selected=selected.sort_values(["pdb_id","selection_status"],kind="stable").drop_duplicates(["pdb_id","component_key"])
    frame=frame.merge(selected[["pdb_id","component_key","chain_id","asym_id","residue_number","selection_status"]],on=["pdb_id","component_key"],how="left",validate="one_to_one")
    if args.limit>0:frame=frame.head(args.limit).copy()
    fasta_dir=DATA/"identities"/"fasta";ccd_dir=DATA/"identities"/"ccd"
    fasta_cache={};ccd_cache={};out=[];errors=[];t0=time.time()
    for n,row in enumerate(frame.itertuples(index=False),1):
        pdb=str(row.pdb_id).upper();comp=str(row.component_key).upper()
        try:
            if pdb not in fasta_cache:
                b=fetch(BASE_FASTA.format(pdb),fasta_dir/f"{pdb}.fasta")
                fasta_cache[pdb]=parse_fasta(b.decode("utf-8",errors="replace"))
                time.sleep(args.delay)
            if comp not in ccd_cache:
                b=fetch(BASE_CCD.format(comp),ccd_dir/f"{comp}_ideal.sdf")
                ccd_cache[comp]=ligand_identity(b)
                time.sleep(args.delay)
            chains=fasta_cache[pdb]
            selected_chain=str(row.chain_id).strip()
            auth_matches=[c for c in chains if selected_chain in c.get("auth_chain_ids",[])]
            matched=auth_matches if auth_matches else [c for c in chains if selected_chain in c["chain_ids"]]
            if len(matched)!=1:
                raise RuntimeError(f"Expected one FASTA entity for ligand-associated auth chain {selected_chain}; found {len(matched)}")
            protein=matched[0]
            lig=ccd_cache[comp]
            rec={"pdb_id":pdb,"component_key":comp,"protein_name":row.protein_name,"species":row.species,
                 "construct":row.construct,"mutation":row.mutation,"focal_ligand":row.focal_ligand,
                 "focal_component_ids":row.focal_component_ids,"structure_chain_id":row.chain_id,
                 "structure_asym_id":row.asym_id,"structure_residue_number":row.residue_number,
                 "release_class":"refined_v2","protein_chain_header":protein["header"],
                 "protein_sequence":protein["sequence"],"protein_sequence_sha256":protein["sequence_sha256"],
                 "protein_chain_ids":json.dumps(protein["chain_ids"]),"protein_auth_chain_ids":json.dumps(protein.get("auth_chain_ids",[])),
                 "protein_chains_json":json.dumps(chains,separators=(",",":")),**lig,"fasta_url":BASE_FASTA.format(pdb),"ccd_sdf_url":BASE_CCD.format(comp)}
            out.append(rec)
        except Exception as e:
            errors.append({"pdb_id":pdb,"component_key":comp,"error":repr(e)})
        if n%25==0 or n==len(frame):print("IDENTITIES",n,len(frame),"success",len(out),"errors",len(errors),"elapsed",round(time.time()-t0,1),flush=True)
    if not out:raise RuntimeError("No OpenPLBind identities were retrieved")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(out).to_csv(args.output,index=False,compression="gzip" if str(args.output).endswith(".gz") else None)
    err_path=args.output.with_name(args.output.stem+"_errors.json")
    err_path.write_text(json.dumps(errors,indent=2),encoding="utf-8")
    run={"status":"COMPLETE" if not errors else "PARTIAL","source_refined_sha256":sha_file(refined),
         "source_manifest_sha256":sha_file(manifest),"source_structure_index_sha256":sha_file(index),
         "output_sha256":sha_file(args.output),"rows_requested":len(frame),"rows_written":len(out),
         "unique_pdbs":len(fasta_cache),"unique_components":len(ccd_cache),"errors":len(errors),
         "rdkit_version":rdBase.rdkitVersion,"identity_only":True,"numeric_affinity_columns_loaded":False,
         "affinity_values_read":False,"chain_mapping":"RCSB FASTA chain list matched to structure_index auth chain_id; exactly one matching entity required",
         "rows_with_resolved_ligand_associated_chain":len(out),"elapsed_s":round(time.time()-t0,2)}
    args.output.with_name("OPENPLBIND_IDENTITY_FETCH_RUN.json").write_text(json.dumps(run,indent=2),encoding="utf-8")
    print("IDENTITY_FETCH_COMPLETE",json.dumps(run,indent=2),flush=True)

if __name__=="__main__":main()

from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
from train import seqhash,sha
ROOT=Path(__file__).resolve().parent
CLEAN=ROOT/'data'/'stereoclean_GPCR_20261209'
FEAT=ROOT/'features'/'bindingdb_features_stereoclean_20261209'
ESM=ROOT/'embeddings'/'BINDINGDB_ESM2_650M_LAYER33_EMBEDDINGS_GPU_V2.npz'
def main():
 ap=argparse.ArgumentParser(description='Build label-free GPCR holdout features by indexing the already verified V3 caches.')
 ap.add_argument('--output-dir',type=Path,default=ROOT/'runs'/'gpcr_test_20261212')
 a=ap.parse_args(); source=CLEAN/'GPCR_TEST_STEREOCLEAN_METADATA_20261209.csv.gz'
 df=pd.read_csv(source,low_memory=False)
 forbidden={'p_affinity_median','p_affinity','affinity','label','target'}
 if forbidden.intersection(df.columns):raise RuntimeError('GPCR metadata contains a label-like column')
 if df.pair_id.duplicated().any():raise RuntimeError('Duplicate GPCR pair_id')
 if not df.endpoint.isin(['Kd','Ki']).all():raise RuntimeError('Unexpected GPCR endpoint')
 if not df.sequence_sha256.eq(df.target_sequence.map(seqhash)).all():raise RuntimeError('GPCR sequence hash mismatch')
 index=pd.read_csv(FEAT/'smiles_index.csv.gz'); smap={s:i for i,s in enumerate(index.smiles_canonical.astype(str))}
 cidx=df.smiles_canonical.astype(str).map(smap)
 if cidx.isna().any():raise RuntimeError('GPCR compound missing from verified ligand cache')
 cidx=cidx.to_numpy(dtype=np.int64)
 mf=np.load(FEAT/'morgan_binary_2048.npy',mmap_mode='r'); cb=np.load(FEAT/'chemberta_mean_fp16.npy',mmap_mode='r')
 esm=np.load(ESM,allow_pickle=False); pmap={s:i for i,s in enumerate(esm['embedded_sequence_sha256'].tolist())}
 pidx=df.sequence_sha256.astype(str).map(pmap)
 if pidx.isna().any():raise RuntimeError('GPCR sequence missing from verified ESM2 cache')
 pidx=pidx.to_numpy(dtype=np.int64)
 arrays={'pair_id':df.pair_id.to_numpy(dtype=str),'endpoint':df.endpoint.to_numpy(dtype=str),
  'protein_embeddings':esm['features'][pidx].astype(np.float32),
  'morgan_2048':mf[cidx].astype(np.float32),
  'chemberta_mean_384':cb[cidx].astype(np.float32)}
 if not all(np.isfinite(arrays[k]).all() for k in ('protein_embeddings','morgan_2048','chemberta_mean_384')):raise RuntimeError('Non-finite GPCR features')
 a.output_dir.mkdir(parents=True,exist_ok=True); out=a.output_dir/'GPCR_TEST_FEATURES.npz'
 if out.exists():raise FileExistsError(out)
 np.savez_compressed(out,**arrays)
 meta={'status':'COMPLETE','source_metadata_sha256':sha(source),'feature_manifest_sha256':sha(FEAT/'RUN.json'),'esm_sha256':sha(ESM),
  'feature_archive_sha256':sha(out),'rows':len(df),'unique_compounds':int(df.smiles_canonical.nunique()),'unique_sequences':int(df.sequence_sha256.nunique()),
  'endpoints':df.endpoint.value_counts().to_dict(),'labels_loaded':False,'labels_accessed':False,
  'cache_coverage':'100% exact canonical SMILES and exact sequence SHA coverage from frozen V3 caches'}
 (a.output_dir/'GPCR_TEST_FEATURES.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
 print(json.dumps(meta,indent=2),flush=True)
if __name__=='__main__':main()

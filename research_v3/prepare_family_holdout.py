from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'data'/'stereoclean_GPCR_20261209'

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser(description='Create label-isolated leave-one-curated-family-out development data.')
 ap.add_argument('--family',default='protease')
 ap.add_argument('--validation-fraction',type=float,default=.15)
 ap.add_argument('--seed',type=int,default=20261212)
 ap.add_argument('--output-dir',type=Path,default=ROOT/'data'/'family_holdout_protease_20261212')
 a=ap.parse_args()
 if not 0.05<=a.validation_fraction<=0.30: raise ValueError('validation fraction must be 0.05..0.30')
 data=pd.read_csv(SOURCE/'BINDINGDB_STEREOCLEAN_DEV_TRAIN_VAL_20261209.csv.gz',low_memory=False).sort_values('pair_id').reset_index(drop=True)
 groups=pd.read_csv(SOURCE/'row_groups.csv.gz').sort_values('pair_id').reset_index(drop=True)
 if not np.array_equal(data.pair_id.to_numpy(),groups.pair_id.to_numpy()): raise RuntimeError('pair_id alignment failure')
 if a.family not in set(groups.curated_family): raise ValueError(f'Unknown family {a.family}')
 held=(groups.curated_family==a.family).to_numpy()
 held_clusters=set(groups.loc[held,'homology_cluster'].astype(str))
 # Remove any non-held-family records sharing a held-family homology cluster.
 collision=(~held)&groups.homology_cluster.astype(str).isin(held_clusters).to_numpy()
 eligible=np.flatnonzero(~held & ~collision)
 if len(eligible)==0: raise RuntimeError('No eligible development rows after homology-cluster exclusion')
 splitter=GroupShuffleSplit(n_splits=1,test_size=a.validation_fraction,random_state=a.seed)
 tr_rel,va_rel=next(splitter.split(eligible,groups=groups.iloc[eligible].homology_cluster.astype(str).to_numpy()))
 tr=eligible[tr_rel]; va=eligible[va_rel]
 if set(groups.iloc[tr].homology_cluster.astype(str)) & set(groups.iloc[va].homology_cluster.astype(str)): raise RuntimeError('Train/validation homology cluster overlap')
 if set(groups.iloc[np.r_[tr,va]].homology_cluster.astype(str)) & held_clusters: raise RuntimeError('Held-family homology cluster leaked into development')
 out=a.output_dir
 out.mkdir(parents=True,exist_ok=False)
 trainval=data.iloc[np.r_[tr,va]].copy().sort_values('pair_id').reset_index(drop=True)
 trainval_groups=groups.iloc[np.r_[tr,va]].copy().sort_values('pair_id').reset_index(drop=True)
 # Re-index split arrays to the physically filtered train+validation table.
 order=pd.Index(trainval.pair_id)
 old_to_new={int(old):int(order.get_loc(pid)) for old,pid in zip(np.r_[tr,va],data.iloc[np.r_[tr,va]].pair_id)}
 tr_new=np.asarray([old_to_new[int(i)] for i in tr],dtype=np.int64)
 va_new=np.asarray([old_to_new[int(i)] for i in va],dtype=np.int64)
 # Test metadata intentionally excludes all affinity labels.
 meta_cols=[c for c in ['pair_id','uniprot_id','target_sequence','sequence_sha256','smiles_canonical','endpoint'] if c in data.columns]
 held_meta=data.loc[held,meta_cols].copy()
 held_meta=held_meta.merge(groups.loc[held,['pair_id','curated_family','homology_cluster']],on='pair_id',how='left',validate='one_to_one').sort_values('pair_id')
 if any(c in held_meta.columns for c in ['p_affinity_median','p_affinity','affinity','label']): raise RuntimeError('Label column leaked into held-family metadata')
 data_path=out/'BINDINGDB_STEREOCLEAN_DEV_TRAIN_VAL_20261209.csv.gz'
 groups_path=out/'row_groups.csv.gz'
 meta_path=out/f'{a.family.upper()}_HELDOUT_METADATA.csv.gz'
 split_path=out/f'lofo_{a.family}.npz'
 trainval.to_csv(data_path,index=False,compression='gzip')
 trainval_groups.to_csv(groups_path,index=False,compression='gzip')
 held_meta.to_csv(meta_path,index=False,compression='gzip')
 np.savez_compressed(split_path,train=tr_new,val=va_new,test=np.empty(0,dtype=np.int64),
  train_pair_id=trainval.iloc[tr_new].pair_id.to_numpy(dtype=str),
  val_pair_id=trainval.iloc[va_new].pair_id.to_numpy(dtype=str),test_pair_id=np.empty(0,dtype=str))
 manifest={'status':'COMPLETE','protocol':'leave-one-curated-family-out; held-family labels excluded from training and validation files','heldout_family':a.family,'seed':a.seed,'validation_fraction':a.validation_fraction,
  'source_data_sha256':sha(SOURCE/'BINDINGDB_STEREOCLEAN_DEV_TRAIN_VAL_20261209.csv.gz'),'source_groups_sha256':sha(SOURCE/'row_groups.csv.gz'),
  'data_sha256':sha(data_path),'groups_sha256':sha(groups_path),'heldout_metadata_sha256':sha(meta_path),
  'heldout_metadata_columns':held_meta.columns.tolist(),'heldout_label_columns_present':False,
  'row_counts':{'source':int(len(data)),'held_family':int(held.sum()),'homology_collision_excluded':int(collision.sum()),'train':int(len(tr_new)),'validation':int(len(va_new)),'heldout_metadata':int(len(held_meta))},
  'family_counts_train':trainval_groups.iloc[tr_new].curated_family.value_counts().to_dict(),
  'family_counts_validation':trainval_groups.iloc[va_new].curated_family.value_counts().to_dict(),
  'homology_clusters_train':int(trainval_groups.iloc[tr_new].homology_cluster.nunique()),'homology_clusters_validation':int(trainval_groups.iloc[va_new].homology_cluster.nunique()),
  'split_sha256':sha(split_path),'split_name':f'lofo_{a.family}','splits':{f'lofo_{a.family}':{'split_sha256':sha(split_path)}}}
 (out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()

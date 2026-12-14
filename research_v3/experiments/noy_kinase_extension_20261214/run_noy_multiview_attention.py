"""Research-only locked-development ranking ablation. Never opens FINAL_RESERVED.
All labels are selected by allowed pair ID before parsing affinity columns.
"""
from pathlib import Path
import argparse,hashlib,json,random,time,sys,os,traceback
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[3]
ARCH=Path(r"E:\research work\GeoFuse-CPI-V2.0-audit")
OUT=Path(__file__).resolve().parent
FAM=ARCH/"experiments"/"family_generalization_20261128"
RANK=ARCH/"experiments"/"ranking_generalization_development_20261129"
DATA=FAM/"BINDINGDB_HUMAN_KDKI_PAIR_AGGREGATES_CONSTRUCT_SPECIFIC_V2.csv.gz"
BASE=FAM/"splits_homology_curated_v7"
FEAT=ROOT/"research_v3"/"features"/"approved_noy_fingerprints_20261213"
ESM=FAM/"BINDINGDB_ESM2_650M_LAYER33_EMBEDDINGS_GPU_V2.npz"
EXT=ARCH/"experiments"/"bindingdb_v2_frozen_lofo_20261129"/"PREDICTIONS_NOY.csv"
CK=ARCH/"models"/"v2.0"/"GEOFUSE_CPI_V2.pt"
ANCH=ARCH/"models"/"v2.0"/"TRAIN_ANCHORS_NO_Y.npz"
FOLDS=["lofo_protease","lofo_GPCR","lofo_ion_channel","lofo_kinase"]
SEEDS=[11,22,33,44,55]
# Equal two-configuration validation budget per neural arm, 20 epochs and patience 5.
CONFIGS={"pair_mse":[(.001,0),(.0005,0)],"pair_rank":[(.001,.1),(.001,.3)],
         "multiview_attention":[(.001,.1),(.001,.3)]}
EPOCHS=20
BATCH=1024
RANK_PAIRS=128
ANCHORS=256
RIDGE=[.1,1.]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for c in iter(lambda:f.read(1<<20),b""):h.update(c)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def write(p,obj):
    p=Path(p); tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,p)
def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def normseq(s):return "".join(str(s).split()).upper().translate(str.maketrans("UBZO","XXXX"))
def seqhash(s):return hashlib.sha256(normseq(s).encode()).hexdigest()
def source_lock():
    m=load(OUT/"MANIFEST_NOY.json"); b=load(BASE/"MANIFEST.json"); fm=load(FEAT/"MANIFEST.json")
    assert sha(BASE/"MANIFEST.json")==m["original_manifest_sha256"]
    assert sha(BASE/"row_groups.csv.gz")==m["row_groups_sha256"]
    assert sha(EXT)==m["external_prediction_manifest_sha256"]
    assert sha(DATA)==b["data_sha256"]
    assert sha(FEAT/"smiles_index.csv.gz")==fm["smiles_index_sha256"]
    assert sha(FEAT/"morgan_binary_2048.npy")==fm["morgan"]["sha256"]
    assert sha(FEAT/"fcfp_count_2048.npy")==fm["fcfp"]["sha256"]
    assert sha(CK)=="b30fd7f5054ea6352d53c2dc854ce0af9cd7d163970c5c4b4b0b7591772d97f4"
    assert sha(ANCH)=="42ddd4d3af1f00f15bf96985adaaa15b821fb67fe6a5f2fddf3fa796a4773769"
    assert sha(ESM)=="bd9655e996ed6cbffb2e1ee6e1ab977994c9b4422719c1bcd6a30b8fb3b991f2"
    files=[DATA,BASE/"MANIFEST.json",BASE/"row_groups.csv.gz",EXT,CK,ANCH,ESM,FEAT/"MANIFEST.json",
           FEAT/"smiles_index.csv.gz",FEAT/"morgan_binary_2048.npy",FEAT/"fcfp_count_2048.npy",OUT/"MANIFEST_NOY.json"]
    for split in FOLDS:
        p=OUT/(split+"_development_only_NOY.npz")
        assert sha(p)==m["splits"][split]["new_hash"]
        files.append(p)
    rec={"status":"INPUTS_HASH_LOCKED","files":{str(p):sha(p) for p in files},"code_sha256":sha(__file__),
         "configs":json.loads(json.dumps(CONFIGS)),"epochs":EPOCHS,"batch":BATCH,"rank_pairs":RANK_PAIRS,"anchors":ANCHORS,
         "ridge":RIDGE,"seeds":SEEDS,"primary_min_pairs":50,"primary_min_clusters":5,
         "selection":"mean endpoint-specific target-macro RMSE on validation only; early stopping patience 5 (strict improvement 1e-5).",
         "bootstrap":"paired hierarchical 5000 reps; report individual 95% intervals; confirmatory co-primary stratum-macro RMSE and ranking gates require both intervals favorable; no independent confirmation claim."}
    p=OUT/"TRAINING_INPUT_LOCK_RANKING_PILOT_V2.json"
    if p.exists():assert load(p)==rec,"Input or configuration lock changed"
    else:write(p,rec)
    return m,b
class Data:
    def __init__(self,split,device,smoke=False):
        self.split=split;self.device=device;self.smoke=smoke
        m=load(OUT/"MANIFEST_NOY.json"); b=load(BASE/"MANIFEST.json")
        z=np.load(OUT/(split+"_development_only_NOY.npz"),allow_pickle=False)
        ids={r:np.asarray(z[r+"_pair_id"],dtype=str) for r in ["train","val","test"]}
        groups=pd.read_csv(BASE/"row_groups.csv.gz",usecols=["pair_id","curated_family","homology_cluster"]).set_index("pair_id")
        reserved_clusters=set(groups.loc[groups.curated_family==b["reserved_family"],"homology_cluster"])
        deny=set(groups.index[groups.homology_cluster.isin(reserved_clusters)])|set(pd.read_csv(EXT,usecols=["pair_id"]).pair_id)
        assert len(deny)==m["excluded_total_unique_pairs"]
        for r,v in ids.items():assert not set(v)&deny and len(v)==m["splits"][split]["counts"][r+"_pair_id"]
        for r,s in [("train","val"),("train","test"),("val","test")]:
            assert not set(ids[r])&set(ids[s])
            assert not set(groups.loc[ids[r],"homology_cluster"])&set(groups.loc[ids[s],"homology_cluster"])
        if smoke:
            # Small training-only subset; no validation/test labels or features needed.
            ids={"train":np.random.default_rng(11).choice(ids["train"],size=min(4096,len(ids["train"])),replace=False)}
        self.all_ids=np.concatenate(list(ids.values()))
        self.roles={}; offset=0
        for r,v in ids.items():
            self.roles[r]=np.arange(offset,offset+len(v));offset+=len(v)
        # Locate allowed physical records using only pair_id, then parse requested columns.
        rawids=pd.read_csv(DATA,usecols=["pair_id"]).pair_id
        assert rawids.is_unique
        self.positions=pd.Series(np.arange(len(rawids),dtype=np.int64)+1,index=rawids)
        self.allowed=set(self.all_ids);self.ids=self.all_ids.copy()
        meta=self.read_selected(self.all_ids,["pair_id","compound_key","target_sequence","sequence_sha256","endpoint","scaffold_key","uniprot_id","smiles_canonical"])
        self.meta=meta
        self.endpoint=meta.endpoint.map({"Kd":0,"Ki":1}).to_numpy(dtype=np.int64)
        self.seq=meta.sequence_sha256.to_numpy(dtype=str)
        self.target=meta.uniprot_id.to_numpy(dtype=str)
        self.group=groups.loc[self.ids,"homology_cluster"].to_numpy(dtype=str)
        self.family=groups.loc[self.ids,"curated_family"].to_numpy(dtype=str)
        self.scaffold=meta.scaffold_key.astype(str).to_numpy()
        keys=pd.read_csv(FEAT/"smiles_index.csv.gz").smiles_canonical.astype(str).to_numpy()
        keymap={k:i for i,k in enumerate(keys.tolist())}
        self.cidx=meta.smiles_canonical.astype(str).map(keymap).to_numpy(dtype=int)
        self.m=np.load(FEAT/"morgan_binary_2048.npy",mmap_mode="r")
        self.f=np.load(FEAT/"fcfp_count_2048.npy",mmap_mode="r")
        with np.load(ESM,allow_pickle=False) as e:
            emap={k:i for i,k in enumerate(e["embedded_sequence_sha256"].tolist())}
            self.rawp=e["features"].astype(np.float32)
        uniq=meta.target_sequence.unique()
        shmap={s:seqhash(s) for s in uniq}
        self.pidx=meta.target_sequence.map(shmap).map(emap).to_numpy(dtype=int)
        assert min(self.cidx)>=0 and min(self.pidx)>=0 and min(self.endpoint)>=0 and max(self.endpoint)<=1
        assert self.m.shape==self.f.shape and self.m.shape[1]==2048 and self.rawp.shape[1]==1280
        assert np.isfinite(self.rawp).all()
        self.p=self.rawp/np.maximum(np.linalg.norm(self.rawp,axis=1,keepdims=True),1e-8)*np.sqrt(1280.)
        self.p=torch.as_tensor(self.p,dtype=torch.float32,device=device)
        self.y=np.full(len(self.ids),np.nan,dtype=np.float32)
        allowed_fit=np.concatenate([self.roles[r] for r in ["train","val"] if r in self.roles])
        self.load_labels(allowed_fit)
        tr=self.roles["train"]
        self.mu=np.array([self.y[tr[self.endpoint[tr]==e]].mean() for e in range(2)],np.float32)
        self.sd=np.array([self.y[tr[self.endpoint[tr]==e]].std() for e in range(2)],np.float32)
        assert np.isfinite(self.mu).all() and np.isfinite(self.sd).all() and (self.sd>0).all()
        self.sd=np.maximum(self.sd,1e-6); self.mu_t=torch.tensor(self.mu,device=device);self.sd_t=torch.tensor(self.sd,device=device)
        self.scaffold_overlap={}
        if not smoke:
            t=set(self.scaffold[tr]);self.scaffold_overlap={r:{"pairs_with_train_scaffold":int(pd.Index(self.scaffold[ix]).isin(t).sum()),"pairs":len(ix)} for r,ix in self.roles.items() if r!="train"}
    def read_selected(self,ids,columns):
        assert set(ids)<=self.allowed
        positions=set(self.positions.loc[ids].to_numpy())
        assert len(positions)==len(ids)
        result=pd.read_csv(DATA,usecols=columns,skiprows=lambda i:i!=0 and i not in positions,low_memory=False)
        assert result.pair_id.is_unique and set(result.pair_id)==set(ids),"Physical source row mismatch"
        return result.set_index("pair_id").loc[ids].reset_index()
    def load_labels(self,ix,freeze_verified=False):
        if "test" in self.roles and np.intersect1d(ix,self.roles["test"]).size and not freeze_verified:
            raise RuntimeError("Held-family labels require verified prediction freeze")
        df=self.read_selected(self.ids[ix],["pair_id","p_affinity_median"])
        y=pd.to_numeric(df.p_affinity_median,errors="coerce").to_numpy(dtype=np.float32)
        assert np.isfinite(y).all()
        self.y[ix]=y
    def input(self,ix):
        c=self.cidx[ix]
        return (self.p[self.pidx[ix]],torch.as_tensor(self.m[c].astype(np.float32),device=self.device),
                torch.as_tensor(np.log1p(self.f[c].astype(np.float32)),device=self.device),
                torch.as_tensor(self.endpoint[ix],dtype=torch.long,device=self.device))
    def truth(self,ix):
        assert np.isfinite(self.y[ix]).all()
        return torch.as_tensor((self.y[ix]-self.mu[self.endpoint[ix]])/self.sd[self.endpoint[ix]],device=self.device)

class PairNet(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.p=nn.Sequential(nn.Linear(1280,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,48),nn.LayerNorm(48))
        if arm=="multiview_attention":
            self.mv_m=nn.Sequential(nn.Linear(2048,64),nn.LayerNorm(64),nn.GELU())
            self.mv_f=nn.Sequential(nn.Linear(2048,64),nn.LayerNorm(64),nn.GELU())
            self.mv_key=nn.Linear(64,48,bias=False);self.mv_value=nn.Linear(64,48,bias=False)
            self.mv_query=nn.Linear(48,48,bias=False);self.endpoint_embedding=nn.Embedding(2,48)
            self.mv_out=nn.Sequential(nn.Linear(48,48),nn.LayerNorm(48),nn.GELU(),nn.Dropout(.10))
        else:
            self.m=nn.Linear(2048,64);self.f=nn.Linear(2048,64)
            self.c=nn.Sequential(nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,48),nn.LayerNorm(48))
        self.shared=nn.Sequential(nn.Linear(192,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.15),nn.Linear(96,48),nn.GELU())
        self.head=nn.Linear(48,2)
    def forward(self,p,m,f,e):
        a=self.p(p)
        if self.arm=="multiview_attention":
            views=torch.stack([self.mv_m(m),self.mv_f(f)],dim=1)
            q=self.mv_query(a+self.endpoint_embedding(e)).unsqueeze(1)
            scores=torch.bmm(q,self.mv_key(views).transpose(1,2))/(48.0**0.5)
            weights=torch.softmax(scores,dim=-1)
            b=self.mv_out(torch.bmm(weights,self.mv_value(views)).squeeze(1))
        else:
            b=self.c(torch.cat([self.m(m),self.f(f)],dim=-1))
        h=self.shared(torch.cat([a,b,a*b,(a-b).abs()],dim=-1))
        return self.head(h).gather(1,e[:,None]).squeeze(1)

class RankSampler:
    def __init__(self,d):
        tr=d.roles["train"]; self.y=d.y
        self.by_ep={e:[] for e in (0,1)}
        table=pd.DataFrame({"ix":tr,"seq":d.seq[tr],"ep":d.endpoint[tr]})
        for (_,ep),g in table.groupby(["seq","ep"],sort=True):
            a=g.ix.to_numpy()
            if len(a)>1 and np.ptp(d.y[a])>0:self.by_ep[int(ep)].append(a)
        assert all(self.by_ep.values()),"No eligible within-sequence endpoint ranking groups"
    def sample(self,rng,n=RANK_PAIRS):
        lhs=[];rhs=[]
        for e in (0,1):
            g=self.by_ep[e]
            for _ in range(n//2):
                a=g[int(rng.integers(len(g)))]
                i=int(rng.choice(a)); j=int(rng.choice(a))
                for _ in range(8):
                    if self.y[i]!=self.y[j]:break
                    j=int(rng.choice(a))
                if self.y[i]==self.y[j]:
                    j=int(rng.choice(a[self.y[a]!=self.y[i]]))
                lhs.append(i);rhs.append(j)
        return np.asarray(lhs),np.asarray(rhs)

def prediction(model,d,ix):
    model.eval();p=[]
    with torch.no_grad():
        for k in range(0,len(ix),2048):
            a=ix[k:k+2048];z=model(*d.input(a)).cpu().numpy()
            p.append(z*d.sd[d.endpoint[a]]+d.mu[d.endpoint[a]])
    x=np.concatenate(p);assert np.isfinite(x).all()
    return x
def target_macro(y,p,g):
    _,inv=np.unique(g,return_inverse=True)
    return float(np.sqrt(np.bincount(inv,weights=(p-y)**2)/np.bincount(inv)).mean())
def val_score(d,ix,p):
    return float(np.mean([target_macro(d.y[ix][m],p[m],d.target[ix][m]) for e in (0,1) if (m:=d.endpoint[ix]==e).any()]))
def step(model,opt,d,order,lo,hi,alpha,check=False):
    ix=np.concatenate([order,lo,hi]);e=torch.as_tensor(d.endpoint[ix],device=d.device)
    q=model(*d.input(ix));truth=d.truth(ix)
    mse=torch.stack([F.mse_loss(q[e==k],truth[e==k]) for k in (0,1) if (e==k).any()]).mean()
    n=len(order);k=len(lo)
    sign=torch.sign(truth[n:n+k]-truth[n+k:])
    assert bool((sign!=0).all())
    rank=F.softplus(-sign*(q[n:n+k]-q[n+k:])).mean()
    loss=mse+alpha*rank
    assert bool(torch.isfinite(loss))
    if check:
        opt.zero_grad(set_to_none=True); (alpha*rank if alpha>0 else mse).backward(retain_graph=True)
        grads=[p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(bool(torch.isfinite(g).all()) for g in grads)
        assert sum(float(g.abs().sum()) for g in grads)>0
    opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
    assert bool(torch.isfinite(gn));opt.step()
    return float(mse.detach()),float(rank.detach()),float(gn)
def train(d,sampler,arm,s,lr,alpha,folder):
    seed(s);rng=np.random.default_rng(s);rng_rank=np.random.default_rng(s+100000)
    model=PairNet(arm).to(d.device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0001)
    tr,va=d.roles["train"],d.roles["val"];best=float("inf");state=None;hist=[];stale=0
    for epoch in range(1,EPOCHS+1):
        model.train();order=rng.permutation(tr);stats=[]
        for i in range(0,len(order),BATCH):
            lo,hi=sampler.sample(rng_rank)
            stats.append(step(model,opt,d,order[i:i+BATCH],lo,hi,alpha))
        vp=prediction(model,d,va);v=val_score(d,va,vp)
        row={"epoch":epoch,"mse":float(np.mean(np.asarray(stats)[:,0])),"rank":float(np.mean(np.asarray(stats)[:,1])),"validation_target_macro":v}
        hist.append(row);print("EPOCH",d.split,arm,s,lr,alpha,row,flush=True)
        if v<best-1e-5:
            best=v;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0;best_epoch=epoch
        else:stale+=1
        if stale>=5:break
    if state is None:raise RuntimeError("No finite validation checkpoint")
    torch.save(state,folder/"CHECKPOINT.pt")
    rec={"arm":arm,"seed":s,"lr":lr,"rank_weight":alpha,"best_validation_target_macro":best,"best_epoch":best_epoch,"parameters":sum(p.numel() for p in model.parameters()),"history":hist,"checkpoint_sha256":sha(folder/"CHECKPOINT.pt")}
    write(folder/"TRAIN.json",rec);model.load_state_dict(state)
    return rec,model

def kernel(d,seednum):
    # Fixed 50:50 generalized Tanimoto of binary Morgan and raw FCFP counts.
    rng=np.random.default_rng(seednum);tr,va,te=[d.roles[r] for r in ("train","val","test")]
    pred=np.empty(len(te),np.float32);records={}
    for e in (0,1):
        ti=tr[d.endpoint[tr]==e];vi=va[d.endpoint[va]==e];qi=te[d.endpoint[te]==e]
        if not len(qi):continue
        # Select distinct compounds from training only; identical anchors for both ridge configs.
        _,u=np.unique(d.cidx[ti],return_index=True)
        anchors=rng.choice(ti[u],size=min(ANCHORS,len(u)),replace=False)
        am=torch.as_tensor(d.m[d.cidx[anchors]].astype(np.float32),device=d.device)
        af=torch.as_tensor(d.f[d.cidx[anchors]].astype(np.float32),device=d.device)
        def sim(x,a):
            dot=x@a.T
            return dot/(x.square().sum(1)[:,None]+a.square().sum(1)[None,:]-dot).clamp_min(1e-8)
        def k(ix):
            cm=torch.as_tensor(d.m[d.cidx[ix]].astype(np.float32),device=d.device)
            cf=torch.as_tensor(d.f[d.cidx[ix]].astype(np.float32),device=d.device)
            return (.5*sim(cm,am)+.5*sim(cf,af)).cpu().numpy()
        def chunks(ix):
            for i in range(0,len(ix),1024):yield ix[i:i+1024]
        n=len(anchors);gram=np.zeros((n,n),np.float64);cross=np.zeros(n,np.float64)
        for ix in chunks(ti):
            K=k(ix).astype(np.float64)
            gram+=K.T@K;cross+=K.T@(d.y[ix]-d.mu[e])
        aval=[np.linalg.solve(gram+lam*np.eye(n),cross) for lam in RIDGE]
        pval=[[] for _ in RIDGE]
        for ix in chunks(vi):
            K=k(ix)
            for j,a in enumerate(aval):pval[j].append((K@a+d.mu[e]).astype(np.float32))
        values=[target_macro(d.y[vi],np.concatenate(v),d.target[vi]) for v in pval]
        j=int(np.argmin(values));q=np.concatenate([(k(ix)@aval[j]+d.mu[e]).astype(np.float32) for ix in chunks(qi)])
        pred[d.endpoint[te]==e]=q
        records[str(e)]={"anchor_pair_ids":d.ids[anchors].tolist(),"ridge_configs":RIDGE,"validation_scores":values,"selected_ridge":RIDGE[j],"coefficients":aval[j].tolist()}
    assert np.isfinite(pred).all()
    return pred,records

def ci(y,p):
    ranks=rankdata(p,method="dense").astype(int)
    bit=np.zeros(int(ranks.max())+2,dtype=np.int64)
    def prefix(k):
        n=0
        while k:n+=bit[k];k-=k&-k
        return n
    order=np.argsort(y,kind="stable");seen=num=den=i=0
    while i<len(order):
        j=i+1
        while j<len(order) and y[order[j]]==y[order[i]]:j+=1
        for k in order[i:j]:
            r=ranks[k];num+=prefix(r-1)+prefix(r);den+=seen
        for k in order[i:j]:
            r=ranks[k]
            while r<len(bit):bit[r]+=1;r+=r&-r
        seen+=j-i;i=j
    return float(num/(2*den)) if den else None
def corr(y,p,spearman=False):
    if len(y)<2 or np.ptp(y)==0 or np.ptp(p)==0:return None
    if spearman:y,p=rankdata(y),rankdata(p)
    return float(np.corrcoef(y,p)[0,1])
def metric(d,ix,p):
    y=d.y[ix];err=p-y;rs=[];coverage=0
    for s in np.unique(d.seq[ix]):
        m=d.seq[ix]==s
        if m.sum()>=5 and np.ptp(y[m])>0:
            # A constant prediction has zero ranking ability, not missing data.
            r=corr(y[m],p[m],True);rs.append(0. if r is None else r);coverage+=int(m.sum())
    return {"n":len(ix),"clusters":len(set(d.group[ix])),"targets":len(set(d.target[ix])),
            "RMSE":float(np.sqrt(np.mean(err**2))),"MAE":float(np.mean(abs(err))),"target_macro_RMSE":target_macro(y,p,d.target[ix]),
            "Pearson":corr(y,p),"Spearman":corr(y,p,True),"C_index":ci(y,p),
            "within_sequence_macro_Spearman":float(np.mean(rs)) if rs else None,"ranking_groups":len(rs),"ranking_pairs":coverage,
            "SD_ratio":float(np.std(p)/np.std(y)) if np.std(y)>0 else None,"mean_error":float(err.mean())}

def reference(d):
    sys.path.insert(0,str(ARCH/"inference"))
    from geofuse_portable_kinase import Predictor
    q=Predictor(CK,ANCH);te=d.roles["test"];p=np.empty(len(te),np.float32)
    for e,head in [(0,"davis"),(1,"metz")]:
        pos=np.flatnonzero(d.endpoint[te]==e)
        for x in range(0,len(pos),1024):
            a=pos[x:x+1024];ix=te[a]
            p[a]=q.predict(head,d.meta.smiles_canonical.iloc[ix].astype(str).tolist(),d.rawp[d.pidx[ix]])
    q.a.close();assert np.isfinite(p).all()
    return p

def smoke(run):
    torch.set_num_threads(2)
    d=Data("lofo_GPCR","cpu",True);sampler=RankSampler(d)
    rng=np.random.default_rng(11);order=rng.choice(d.roles["train"],256,replace=False)
    lo,hi=sampler.sample(rng,64)
    assert np.all(d.seq[lo]==d.seq[hi]) and np.all(d.endpoint[lo]==d.endpoint[hi]) and np.all(d.y[lo]!=d.y[hi])
    rec={"status":"PASS","training_rows_only":len(d.ids),"held_family_labels_loaded":False,"reserved_file_opened":False,
         "rank_pairs":len(lo),"eligible_rank_groups":{str(k):len(v) for k,v in sampler.by_ep.items()},"arms":{}}
    for arm,cfg in CONFIGS.items():
        lr,alpha=cfg[0];seed(11);model=PairNet(arm)
        opt=torch.optim.AdamW(model.parameters(),lr=lr)
        mse,rank,gn=step(model,opt,d,order,lo,hi,alpha,True)
        rec["arms"][arm]={"finite_gradient":True,"mse":mse,"rank":rank,"gradient_norm":gn}
    write(run/"SMOKE.json",rec);print("SMOKE_PASS",json.dumps(rec),flush=True)

def run_fold(split,seedlist,folder,device,score_test=True):
    d=Data(split,device);sampler=RankSampler(d);te=d.roles["test"]
    freeze_path=folder/"FREEZE.json";predpath=folder/"PREDICTIONS_NOY.npz"
    if freeze_path.exists():
        fr=load(freeze_path);assert sha(predpath)==fr["prediction_sha256"] and fr["seeds"]==seedlist and fr["input_lock_sha256"]==sha(OUT/"TRAINING_INPUT_LOCK_RANKING_PILOT_V2.json")
        with np.load(predpath,allow_pickle=False) as z:
            assert np.array_equal(z["pair_id"],d.ids[te])
            preds={k:z[k] for k in z.files if k!="pair_id"}
    else:
        assert not predpath.exists(),"Partial prediction artifact; refuse overwrite"
        preds={"train_mean":d.mu[d.endpoint[te]],"frozen_v2_reference":reference(d)}
        selected={}
        for s in seedlist:
            for arm,cfg in CONFIGS.items():
                trials=[]
                for i,(lr,alpha) in enumerate(cfg):
                    q=folder/f"{arm}_{s}_cfg{i}";q.mkdir(exist_ok=True)
                    if (q/"TRAIN.json").exists():
                        rec=load(q/"TRAIN.json");assert sha(q/"CHECKPOINT.pt")==rec["checkpoint_sha256"] and rec["lr"]==lr and rec["rank_weight"]==alpha
                    else:rec,_=train(d,sampler,arm,s,lr,alpha,q)
                    trials.append((rec,q))
                rec,q=min(trials,key=lambda t:t[0]["best_validation_target_macro"])
                model=PairNet(arm).to(device);model.load_state_dict(torch.load(q/"CHECKPOINT.pt",map_location=device,weights_only=True))
                key=f"{arm}_{s}";preds[key]=prediction(model,d,te)
                selected[key]={"chosen":q.name,"validation_score":rec["best_validation_target_macro"],"candidate_scores":[t[0]["best_validation_target_macro"] for t in trials]}
            kp,kr=kernel(d,s);preds[f"chem_kernel_{s}"]=kp
            write(folder/f"KERNEL_{s}.json",kr)
            print("SEED_PREDICTIONS_READY",split,s,flush=True)
        assert all(np.isfinite(v).all() and len(v)==len(te) for v in preds.values())
        np.savez_compressed(predpath,pair_id=d.ids[te],**preds)
        fr={"status":"DEVELOPMENT_PREDICTIONS_FROZEN_BEFORE_TEST_LABEL_PARSE","prediction_sha256":sha(predpath),
            "input_lock_sha256":sha(OUT/"TRAINING_INPUT_LOCK_RANKING_PILOT_V2.json"),"split":split,"seeds":seedlist,"selected":selected,
            "scaffold_overlap":d.scaffold_overlap,"train_counts":{str(e):int((d.endpoint[d.roles["train"]]==e).sum()) for e in (0,1)},
            "val_count":len(d.roles["val"]),"test_count":len(te),"test_labels_loaded":False}
        write(freeze_path,fr)
    assert sha(predpath)==load(freeze_path)["prediction_sha256"]
    if score_test:
        # Test-label access is opt-in and must only occur under a separately authorised evaluation protocol.
        d.load_labels(te,freeze_verified=True)
        metrics={}
        for name,pred in preds.items():
            metrics[name]={}
            for e,label in [(0,"Kd"),(1,"Ki")]:
                m=d.endpoint[te]==e
                if m.any():metrics[name][label]=metric(d,te[m],pred[m])
        np.savez_compressed(folder/"DEVELOPMENT_SCORING_LOCAL.npz",pair_id=d.ids[te],y=d.y[te],endpoint=d.endpoint[te],target=d.target[te],seq=d.seq[te],cluster=d.group[te])
        write(folder/"RESULT.json",{"status":"DEVELOPMENT_ONLY_SCORED","freeze_sha256":sha(freeze_path),"scoring_sha256":sha(folder/"DEVELOPMENT_SCORING_LOCAL.npz"),"metrics":metrics,"seeds":seedlist,"split":split})
        print("FOLD_COMPLETE_SCORED",split,seedlist,flush=True)
    else:
        write(folder/"RESULT.json",{"status":"PREDICTIONS_FROZEN_UNSCORED","freeze_sha256":sha(freeze_path),"test_labels_loaded":False,"seeds":seedlist,"split":split})
        print("FOLD_PREDICTIONS_FROZEN_UNSCORED",split,seedlist,flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--mode",choices=["smoke","screen"],required=True);ap.add_argument("--split",choices=FOLDS,default="lofo_GPCR");ap.add_argument("--pilot",action="store_true");ap.add_argument("--freeze-only",action="store_true",help="Freeze held-family predictions without loading test labels")
    a=ap.parse_args();source_lock()
    if a.mode=="smoke":
        smoke(OUT);return
    # Explicitly require GPU; do not silently launch a long CPU job.
    if not torch.cuda.is_available():raise RuntimeError("GPU not available; screen not started")
    torch.set_num_threads(3)
    # This process is launched by a queue only after the prior GPU work finishes.
    runs=OUT/"runs_noy_multiview_attention_20261213"/("pilot" if a.pilot else "screen");runs.mkdir(parents=True,exist_ok=True)
    folder=runs/a.split;folder.mkdir(exist_ok=True)
    seeds=[SEEDS[0]] if a.pilot else SEEDS
    if (folder/"RESULT.json").exists():
        r=load(folder/"RESULT.json");assert r["freeze_sha256"]==sha(folder/"FREEZE.json") and r["seeds"]==seeds
        if r.get("status")=="DEVELOPMENT_ONLY_SCORED": assert sha(folder/"DEVELOPMENT_SCORING_LOCAL.npz")==r["scoring_sha256"]
        if r.get("status")=="PREDICTIONS_FROZEN_UNSCORED": assert r.get("test_labels_loaded") is False
        print("ALREADY_COMPLETE",a.split,flush=True);return
    with threadpool_limits(limits=3):
        try:run_fold(a.split,seeds,folder,"cuda",score_test=not a.freeze_only)
        except Exception:
            with (folder/"FAILURES.log").open("a",encoding="utf-8") as f:f.write(time.strftime("%Y-%m-%dT%H:%M:%S")+"\n"+traceback.format_exc()+"\n")
            raise

if __name__=="__main__":main()

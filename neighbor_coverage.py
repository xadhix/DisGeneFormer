import numpy as np
from collections import defaultdict
RAW="data/disease_net/raw_cui"
cuis=[l.strip() for l in open(f"{RAW}/all_diseases.tsv") if l.strip().startswith("C")]
idx={c:i for i,c in enumerate(cuis)}
def load(fn):
    m=defaultdict(set)
    for l in open(f"{RAW}/{fn}"):
        p=l.rstrip("\n").split("\t")
        if len(p)>=2 and p[0] in idx: m[p[0]].add(p[1])
    return m
def block(m):
    toks=sorted({t for s in m.values() for t in s}); ti={t:j for j,t in enumerate(toks)}
    X=np.zeros((len(cuis),len(toks)),dtype=np.float32)
    for c,s in m.items():
        for t in s: X[idx[c],ti[t]]=1
    return X
X=np.concatenate([block(load("disease_umls.tsv")),block(load("disease_pathway.tsv"))],axis=1)
nr=np.linalg.norm(X,axis=1,keepdims=True); nr[nr==0]=1; Xn=X/nr
trg=defaultdict(set)
for l in open("data/training/train_disgenet_cui_train.tsv"):
    g,d,s=l.rstrip("\n").split("\t"); trg[d].add(g)
train=set(trg)
teg=defaultdict(set)
for l in open("data/training/train_disgenet_cui_test.tsv"):
    g,d,s=l.rstrip("\n").split("\t"); teg[d].add(g)
out=open("/tmp/neighbor_coverage.csv","w")
out.write("disease,TP,n_seen_top32,max_seen_cos,n_borrowable,frac_borrowable\n")
for t in teg:
    if t not in idx:
        continue
    v=Xn[idx[t]]
    if v.dot(v)<1e-6:
        out.write(f"{t},{len(teg[t])},0,0.0,0,0.0\n"); continue
    sims=Xn@v; order=np.argsort(-sims)
    top=[cuis[o] for o in order if cuis[o]!=t][:32]
    seen=[c for c in top if c in train]
    mcos=max([float(sims[idx[c]]) for c in seen], default=0.0)
    sg=set()
    for c in seen: sg|=trg[c]
    borrow=teg[t]&sg
    out.write(f"{t},{len(teg[t])},{len(seen)},{mcos:.4f},{len(borrow)},{len(borrow)/max(1,len(teg[t])):.4f}\n")
out.close(); print("wrote /tmp/neighbor_coverage.csv")

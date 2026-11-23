import numpy as np
from collections import defaultdict
RAW="data/disease_net/raw_cui"; T="C0271990"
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
nrm=np.linalg.norm(X,axis=1,keepdims=True); nrm[nrm==0]=1; Xn=X/nrm
sim=Xn@Xn[idx[T]]; order=np.argsort(-sim)
train=set(l.split("\t")[1] for l in open("data/training/train_disgenet_cui_train.tsv"))
name={}
for l in open(f"{RAW}/disease_text.tsv"):
    p=l.rstrip("\n").split("\t",1); name[p[0]]=p[1] if len(p)>1 else ""
print(f"top-12 feature-kNN neighbours of {T} ({name.get(T,'')}):")
k=0
for o in order:
    if cuis[o]==T: continue
    c=cuis[o]; print(f"  cos={sim[o]:.3f}  {c}  [{'SEEN' if c in train else 'test'}]  {name.get(c,'')[:42]}")
    k+=1
    if k>=12: break
# beta-Thal (C0005283) associated with HBB(3043) in training?
hbb=[l for l in open("data/training/train_disgenet_cui_train.tsv") if l.startswith("3043\t") and "\tC0005283\t" in l]
print("\nbeta-Thal (C0005283) -- HBB(3043) training edge:", "YES" if hbb else "NO", "|", (hbb[0].strip() if hbb else ""))

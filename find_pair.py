import numpy as np
from collections import defaultdict
RAW="data/disease_net/raw_cui"; GP="/home/fr/fr_fr/fr_ar643/wks/syndata/data/universe/genes.tsv"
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
name={}
for l in open(f"{RAW}/disease_text.tsv"):
    p=l.rstrip("\n").split("\t",1); name[p[0]]=(p[1] if len(p)>1 else "")
sym={}
for l in open(GP):
    p=l.rstrip("\n").split("\t"); 
    if len(p)>=2: sym[p[0]]=p[1]
cand=[]
for t in teg:
    if t not in idx: continue
    v=Xn[idx[t]]
    if v.dot(v)<1e-6 or len(teg[t])>15: continue
    sims=Xn@v
    # top seen neighbour, requiring it to be clearly ahead (not a giant tie)
    ssort=np.argsort(-sims)
    seen_nb=None
    for o in ssort:
        c=cuis[o]
        if c==t or c not in train: continue
        seen_nb=(c,float(sims[o])); break
    if not seen_nb: continue
    s,cos=seen_nb
    # count how many share this exact top cosine (tie size) -> prefer distinct
    tie=int(np.sum(np.abs(sims-cos)<1e-4))
    shared=teg[t]&trg[s]
    if shared and cos>=0.80 and tie<=6:
        cand.append((cos,-tie,t,s,sorted(shared)))
cand.sort(reverse=True)
print("held-out disease  <->  SEEN kNN neighbour  | shared gene(s)  (cos, tie-size)")
for cos,negtie,t,s,shared in cand[:15]:
    gs=[sym.get(g,g) for g in shared[:3]]
    print(f"  {t} {name.get(t,'')[:26]:26} <-> {s} {name.get(s,'')[:26]:26} | {gs}  (cos={cos:.2f}, tie={-negtie})")

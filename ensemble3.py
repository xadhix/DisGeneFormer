#!/usr/bin/env python3
"""3-way inference ensemble: mean per-gene held-out scores of
  bip  = bip_L2_drop0p8  (best single, R-prec 0.0816)
  cw   = cw_p1           (confidence-weighted, 0.0770)
  attn = hiconf0p1_attn  (new: attention agg + hiconf>=0.1, 0.0801)
Reports every 2-way and the 3-way combo; writes the 3-way per-disease dump."""
import numpy as np, pandas as pd, sys, os
BIP  = "results/bip_sweep_20261115/bip_L2_drop0p8/all_gene_scores.tsv.gz"
CW   = "results/confweight_20261115/cw_p1/all_gene_scores.tsv.gz"
ATTN = "results/tree_l2_20261118/hiconf0p1_attn/all_gene_scores.tsv.gz"
TEST = "data/training/train_disgenet_cui_test.tsv"
KS = [5, 20, 50]

def load(p, name):
    print(f"[load] {name}: {p}", flush=True)
    d = pd.read_csv(p, sep="\t", usecols=["disease", "gene_id", "score"])
    d["disease"] = d["disease"].astype(str); d["gene_id"] = d["gene_id"].astype(int)
    return d
dB, dC, dA = load(BIP,"bip"), load(CW,"cw"), load(ATTN,"attn")

# align: fast path if all three share identical (disease,gene_id) row order, else merge
def same_keys(x, y):
    return len(x)==len(y) and (x["gene_id"].values==y["gene_id"].values).all() \
        and (x["disease"].values[:200000]==y["disease"].values[:200000]).all()
if same_keys(dB,dC) and same_keys(dB,dA):
    print("[align] identical row order — fast path", flush=True)
    base = dB[["disease","gene_id"]].copy()
    sB, sC, sA = dB["score"].values, dC["score"].values, dA["score"].values
else:
    print("[align] merging on (disease,gene_id)", flush=True)
    m = dB.rename(columns={"score":"sB"}).merge(
            dC.rename(columns={"score":"sC"}), on=["disease","gene_id"]).merge(
            dA.rename(columns={"score":"sA"}), on=["disease","gene_id"])
    base = m[["disease","gene_id"]].copy()
    sB, sC, sA = m["sB"].values, m["sC"].values, m["sA"].values
del dB, dC, dA
print(f"[ok] {len(base):,} aligned rows", flush=True)

test = pd.read_csv(TEST, sep="\t", header=None, names=["gene","dis","s"])
test["gene"]=test["gene"].astype(int); test["dis"]=test["dis"].astype(str)
test = test[test["dis"].isin(set(base["disease"].unique()))]
pos_by = test.groupby("dis")["gene"].apply(lambda s:set(int(x) for x in s)).to_dict()
print(f"[pos] {len(test)} positives over {len(pos_by)} diseases", flush=True)

dis = base["disease"].values; gid = base["gene_id"].values
# group row-index ranges once (stable order preserved within disease)
order_d = {}
import itertools
# build per-disease index slices assuming contiguous blocks; else fallback to np.where
contig = (dis[:-1]==dis[1:]).sum() >= len(dis)-len(pos_by)-5
def disease_rows():
    if contig:
        idx=0; n=len(dis)
        while idx<n:
            d=dis[idx]; j=idx
            while j<n and dis[j]==d: j+=1
            yield d, slice(idx,j); idx=j
    else:
        for d in pd.unique(dis):
            yield d, np.where(dis==d)[0]

def evalc(score):
    rp=[]; rec={k:[] for k in KS}; prec={k:[] for k in KS}; rows=[]
    for d, sl in disease_rows():
        pg = pos_by.get(d)
        if not pg: continue
        g = gid[sl]; sc = score[sl]
        o = np.argsort(-sc, kind="stable"); ranked = g[o]
        pos_mask = np.isin(ranked, np.fromiter(pg, int))
        tp=int(pos_mask.sum())
        if tp==0: continue
        pr = np.flatnonzero(pos_mask)+1
        row={"disease":d,"n_positives":tp}
        for k in KS:
            h=int((pr<=k).sum()); rec[k].append(h/tp); prec[k].append(h/k)
            row[f"recall@{k}"]=h/tp; row[f"precision@{k}"]=h/k
        rtp=int((pr<=tp).sum())/tp; rp.append(rtp); row["recall@TP"]=rtp
        row["positive_ranks"]=";".join(map(str,pr.tolist())); rows.append(row)
    return rp, rec, rows

combos = {
    "bip":            sB,
    "cw":             sC,
    "attn":           sA,
    "bip+cw":         0.5*(sB+sC),
    "bip+attn":       0.5*(sB+sA),
    "cw+attn":        0.5*(sC+sA),
    "bip+cw+attn":    (sB+sC+sA)/3.0,
}
print("\n=== combo | R-precision | recall@50 | recall@20 | recall@5 ===")
best=None
for name, sc in combos.items():
    rp, rec, rows = evalc(sc)
    r = lambda x: float(np.mean(x))
    print(f"{name:14s}  Rprec={r(rp):.4f}  r@50={r(rec[50]):.4f}  r@20={r(rec[20]):.4f}  r@5={r(rec[5]):.4f}  (n={len(rp)})")
    if name=="bip+cw+attn":
        pd.DataFrame(rows).to_csv("results/ensemble_3way_per_disease.csv", index=False)
        print("[wrote] results/ensemble_3way_per_disease.csv")

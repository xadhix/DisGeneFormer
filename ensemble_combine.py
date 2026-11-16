#!/usr/bin/env python3
"""#4 Inference ensemble: average the per-gene held-out scores of two models
(bip_L2_drop0p8, the best single model, and cw_p1, confidence-weighted) and
recompute recall@k / recall@TP (R-precision) over the 992 held-out diseases.

Score dumps are long format: disease<TAB>gene_id<TAB>score, one row per
(held-out disease, gene) = 992 x 23804 rows, genes in identical sorted order
per disease across both files (same eval code, test tsv, gene universe)."""
import numpy as np, pandas as pd, sys

A = "results/bip_sweep_20261115/bip_L2_drop0p8/all_gene_scores.tsv.gz"   # R-prec 0.0816
B = "results/confweight_20261115/cw_p1/all_gene_scores.tsv.gz"           # R-prec 0.0770
TEST = "data/training/train_disgenet_cui_test.tsv"
KS = [5, 20, 50]

print("[load] A (bip_L2_drop0p8) ...", flush=True)
dfA = pd.read_csv(A, sep="\t")                     # disease, gene_id, score
print("[load] B (cw_p1) ...", flush=True)
dfB = pd.read_csv(B, sep="\t", usecols=["disease", "gene_id", "score"])
assert len(dfA) == len(dfB), f"row mismatch {len(dfA)} vs {len(dfB)}"

# alignment: full assert on the two small key columns (int + head/tail disease spot-check)
assert (dfA["gene_id"].values == dfB["gene_id"].values).all(), "gene_id columns not aligned"
for sl in (slice(0, 200000), slice(-200000, None)):
    assert (dfA["disease"].values[sl] == dfB["disease"].values[sl]).all(), "disease order mismatch"
print(f"[ok] aligned, {len(dfA):,} rows", flush=True)

df = dfA[["disease", "gene_id"]].copy()
df["score"] = 0.5 * (dfA["score"].values + dfB["score"].values)   # ensemble = mean
del dfA, dfB

# held-out positives
test = pd.read_csv(TEST, sep="\t", header=None, names=["gene", "dis", "score"])
test["gene"] = test["gene"].astype(int); test["dis"] = test["dis"].astype(str)
dis_in_dump = set(df["disease"].unique())
test = test[test["dis"].isin(dis_in_dump)]
pos_by_dis = test.groupby("dis")["gene"].apply(lambda s: set(int(x) for x in s)).to_dict()
print(f"[pos] {len(test)} positives over {len(pos_by_dis)} diseases", flush=True)

recalls = {k: [] for k in KS}
precisions = {k: [] for k in KS}
rprec = []
auc_full = []   # rank-based AUC over the full gene universe (pos vs all non-pos)
rows = []       # per-disease, for the notebook

for d, sub in df.groupby("disease", sort=False):
    pg = pos_by_dis.get(d)
    if not pg:
        continue
    genes = sub["gene_id"].to_numpy()
    sc = sub["score"].to_numpy()
    order = np.argsort(-sc, kind="stable")
    ranked = genes[order]
    pg_arr = np.array(sorted(pg), dtype=np.int64)
    pos_mask = np.isin(ranked, pg_arr)
    tp = int(pos_mask.sum())
    if tp == 0:
        continue
    pos_ranks = np.flatnonzero(pos_mask) + 1          # 1-based
    row = {"disease": d, "n_positives": tp}
    for k in KS:
        hit = int((pos_ranks <= k).sum())
        recalls[k].append(hit / tp)
        precisions[k].append(hit / k)
        row[f"recall@{k}"] = hit / tp
        row[f"precision@{k}"] = hit / k
    rtp = int((pos_ranks <= tp).sum()) / tp
    rprec.append(rtp); row["recall@TP"] = rtp
    N = len(ranked)
    auc_full.append(float(np.mean((N - pos_ranks) / (N - tp))))
    row["positive_ranks"] = ";".join(map(str, pos_ranks.tolist()))
    rows.append(row)

pd.DataFrame(rows).to_csv("results/ensemble_bip_cw_per_disease.csv", index=False)
print("[wrote] results/ensemble_bip_cw_per_disease.csv", flush=True)

def m(x): return float(np.mean(x))
print("\n=== #4 ENSEMBLE  mean(bip_L2_drop0p8, cw_p1)  held-out eval ===")
print(f"diseases scored : {len(rprec)}")
for k in KS:
    print(f"recall@{k:<3}: {m(recalls[k]):.4f}   precision@{k:<3}: {m(precisions[k]):.4f}")
print(f"recall@TP (R-prec): {m(rprec):.4f}   (= precision@TP)")
print(f"AUC (full-universe rank): {m(auc_full):.4f}")
print("\n--- single-model reference (same eval) ---")
print("bip_L2_drop0p8 : recall@50 0.2725  R-prec 0.0816  AUC(sampled) 0.755")
print("cw_p1          : recall@50 0.2855  R-prec 0.0770  AUC(sampled) 0.732")

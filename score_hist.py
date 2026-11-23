import gzip, numpy as np, sys
B = "results/ranksweep2_20261111T235604/B_tau0p5"
pos = set()
for line in open("data/training/train_disgenet_cui_test.tsv"):
    p = line.rstrip("\n").split("\t")
    if len(p) >= 2:
        pos.add((p[1], p[0]))        # (disease_CUI, gene)
NB = 50
Hall = np.zeros(NB); Hpos = np.zeros(NB); Hneg = np.zeros(NB)
n = 0
with gzip.open(f"{B}/all_gene_scores.tsv.gz", "rt") as f:
    next(f)
    for line in f:
        d, g, s = line.rstrip("\n").split("\t")
        b = min(int(float(s) * NB), NB - 1)
        Hall[b] += 1
        if (d, g) in pos: Hpos[b] += 1
        else: Hneg[b] += 1
        n += 1
with open(f"{B}/score_hist.csv", "w") as o:
    o.write("bin_left,all,pos,neg\n")
    for i in range(NB):
        o.write(f"{i/NB:.3f},{int(Hall[i])},{int(Hpos[i])},{int(Hneg[i])}\n")
# quick summary
allc = Hall.sum()
print(f"rows={n}  positives={int(Hpos.sum())}  frac_scores<0.1={Hall[:5].sum()/allc:.4f}  frac<0.5={Hall[:25].sum()/allc:.4f}  median_bin~{np.searchsorted(np.cumsum(Hall), allc/2)/NB:.2f}")
print(f"positives: frac<0.5={Hpos[:25].sum()/Hpos.sum():.4f}  frac>0.9={Hpos[45:].sum()/Hpos.sum():.4f}")

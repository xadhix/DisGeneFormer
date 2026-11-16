import sys, numpy as np
RAW = "data/disease_net/raw_cui"
MRCONSO = "/home/fr/fr_fr/fr_ar643/wks/syndata/data/umls/2026AA/META/MRCONSO.RRF"
MRDEF = "/home/fr/fr_fr/fr_ar643/wks/syndata/data/umls/2026AA/META/MRDEF.RRF"
import os
cuis = [l.strip() for l in open(f"{RAW}/all_diseases.tsv") if l.strip()]
cset = set(cuis)
name = {}      # CUI -> preferred ENG name
pref = set()   # CUIs where we already took an ISPREF=Y name
with open(MRCONSO, encoding="utf-8", errors="replace") as f:
    for line in f:
        p = line.split("|")
        if len(p) < 15 or p[1] != "ENG":
            continue
        c = p[0]
        if c not in cset:
            continue
        if c in pref:
            continue
        s = p[14].strip()
        if not s:
            continue
        if p[6] == "Y":          # preferred term
            name[c] = s; pref.add(c)
        elif c not in name:
            name[c] = s          # fallback: first ENG term
defs = {}
if os.path.exists(MRDEF):
    with open(MRDEF, encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.split("|")
            if len(p) < 6: continue
            c = p[0]
            if c in cset and c not in defs and p[5].strip():
                defs[c] = p[5].strip()
with open(f"{RAW}/disease_text.tsv", "w", encoding="utf-8") as o:
    for c in cuis:
        t = name.get(c, c)
        if c in defs:
            t = f"{t}. {defs[c]}"
        o.write(f"{c}\t{t}\n")
print(f"CUIs={len(cuis)} named={len(name)} ({100*len(name)/len(cuis):.1f}%) with_def={len(defs)}")
print("sample:", [f"{c}:{name.get(c,c)[:40]}" for c in cuis[:3]])

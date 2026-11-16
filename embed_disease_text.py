import numpy as np, torch
from sentence_transformers import SentenceTransformer
RAW = "data/disease_net/raw_cui"
ids, texts = [], []
for l in open(f"{RAW}/disease_text.tsv", encoding="utf-8"):
    c, t = l.rstrip("\n").split("\t", 1); ids.append(c); texts.append(t)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = None
for mn in ["pritamdeka/S-PubMedBert-MS-MARCO", "sentence-transformers/all-MiniLM-L6-v2"]:
    try:
        model = SentenceTransformer(mn, device=dev); used = mn; break
    except Exception as e:
        print(f"[skip] {mn}: {repr(e)[:120]}")
assert model is not None, "no embedding model could be loaded"
emb = model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
np.savez(f"{RAW}/disease_text_emb.npz", ids=np.array(ids), emb=emb.astype(np.float32))
print(f"OK model={used} dim={emb.shape[1]} n={emb.shape[0]} dev={dev}")

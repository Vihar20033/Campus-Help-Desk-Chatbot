import os
import json
import numpy as np
from pathlib import Path

INDEX_DIR = Path("index")

def load_meta():
    with open(INDEX_DIR / "metadata.json", "r", encoding="utf-8") as f:
        return json.load(f)

def search_faiss(query_emb, top_k=3):
    try:
        import faiss
        idx = faiss.read_index(str(INDEX_DIR / "faiss_index.bin"))
        import numpy as np
        q = query_emb.astype('float32').reshape(1, -1)
        faiss.normalize_L2(q)
        scores, ids = idx.search(q, top_k)
        scores = scores[0].tolist()
        ids = ids[0].tolist()
        return scores, ids
    except Exception as e:
        raise RuntimeError("FAISS search failed: " + str(e))

def search_sklearn(query_emb, top_k=3):
    emb = np.load(INDEX_DIR / "embeddings.npy")
    def norm(a):
        n = np.linalg.norm(a, axis=1, keepdims=True)
        n[n==0] = 1.0
        return a / n
    emb_n = norm(emb)
    q = query_emb.reshape(1, -1)
    q_n = q / (np.linalg.norm(q) + 1e-12)
    sims = (emb_n @ q_n.T).squeeze()
    idxs = np.argsort(-sims)[:top_k]
    scores = sims[idxs].tolist()
    return scores, idxs.tolist()

def semantic_search(query_emb, top_k=3):
    try:
        scores, ids = search_faiss(query_emb, top_k=top_k)
        return scores, ids
    except Exception:
        scores, ids = search_sklearn(query_emb, top_k=top_k)
        return scores, ids

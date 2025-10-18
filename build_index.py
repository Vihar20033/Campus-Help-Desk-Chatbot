import os
import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path("data/kb.csv")
OUT_DIR = Path("index")
OUT_DIR.mkdir(exist_ok=True)

def load_kb(path=DATA_PATH):
    df = pd.read_csv(path)
    df['text'] = df[['question','answer','keywords']].astype(str).agg(" ||| ".join, axis=1)
    return df

def build_embeddings(texts, model_name="all-MiniLM-L6-v2"):
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise RuntimeError("sentence-transformers is required. pip install -r requirements.txt") from e
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    return embeddings

def save_numpy(arr, path):
    np.save(path, arr)

def try_faiss_save(embeddings):
    try:
        import faiss
        emb = embeddings.astype('float32')
        faiss.normalize_L2(emb)
        dim = emb.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(emb)
        faiss.write_index(index, str(OUT_DIR / "faiss_index.bin"))
        print("FAISS index saved.")
        return True
    except Exception as e:
        print("FAISS not available or failed:", e)
        return False

def sklearn_fallback_save(embeddings):
    # Save embeddings and use sklearn for similarity at query time
    save_numpy(embeddings, OUT_DIR / "embeddings.npy")
    print("Embeddings saved for sklearn fallback.")

def save_metadata(df):
    import json
    meta = df[['id','title','question','answer','source']].to_dict(orient='records')
    with open(OUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

def main():
    df = load_kb()
    texts = df['text'].tolist()
    embeddings = build_embeddings(texts)
    saved = try_faiss_save(embeddings)
    if not saved:
        sklearn_fallback_save(embeddings)
    save_metadata(df)
    print("Index build completed. Output in 'index/'")

if __name__ == "__main__":
    main()

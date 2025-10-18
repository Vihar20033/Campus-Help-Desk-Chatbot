# This code converts text or sentences into numerical vectors (embeddings) using a pre-trained NLP model (all-MiniLM-L6-v2) from the sentence-transformers library.
# These embeddings are useful for tasks like semantic search, similarity comparison, or chatbot understanding.
from sentence_transformers import SentenceTransformer
import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model

def embed_texts(texts):
    model = get_model()
    emb = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return emb

def embed_query(q):
    return embed_texts([q])[0]


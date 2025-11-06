# rag_helpers.py
# Embedding helpers and a small wrapper for FAISS search using sentence-transformers.

from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

def load_embedder(model_name="all-MiniLM-L6-v2"):
    """Returns a SentenceTransformer instance."""
    model = SentenceTransformer(model_name)
    return model

def embed_texts(embedder, texts, normalize=True):
    """
    Embed a list of texts with the provided embedder.
    Returns numpy array (N, D). If normalize=True, L2-normalize (for inner product cosine).
    """
    emb = embedder.encode(texts, convert_to_numpy=True)
    if normalize:
        faiss.normalize_L2(emb)
    return emb

def search_index(index, query_emb, k=5):
    """
    Run a FAISS search. query_emb: np.array shape (1, D) or (N, D)
    Returns (distances, indices).
    """
    # ensure L2-normalized if using cos-sim via inner product
    faiss.normalize_L2(query_emb)
    D, I = index.search(query_emb, k)
    return D, I

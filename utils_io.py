# utils_io.py
# Simple FAISS and metadata I/O helpers.

import faiss
import pickle
from pathlib import Path

def load_faiss_index(path, dim):
    """
    Load a FAISS index from path if exists and dimension matches.
    Otherwise create a new IndexFlatIP of given dim.
    """
    p = Path(path)
    if not p.exists():
        return faiss.IndexFlatIP(dim)
    try:
        idx = faiss.read_index(str(p))
        if getattr(idx, "d", None) != dim:
            # dimension mismatch -> create new index
            return faiss.IndexFlatIP(dim)
        return idx
    except Exception:
        return faiss.IndexFlatIP(dim)

def save_faiss_index(index, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(p))

def load_meta(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, "rb") as f:
        return pickle.load(f)

def save_meta(meta_list, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(meta_list, f)
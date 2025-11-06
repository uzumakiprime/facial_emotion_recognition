# streamlit_run_app.py
# Full Streamlit app that wires model_builder, rag_helpers, utils_io.
# Put this file alongside the other modules and a 'models' folder containing weights.

import streamlit as st
from PIL import Image
import numpy as np
import io
import random
import pandas as pd
from pathlib import Path
import threading

from model_builder import build_hybrid_vgg14_densenet121
from utils_io import load_faiss_index, save_faiss_index, load_meta, save_meta  # note: use correct names
from utils_io import load_faiss_index as _load_index  # fallback
from utils_io import save_faiss_index as _save_index
from utils_io import load_meta as _load_meta, save_meta as _save_meta
from rag_helpers import load_embedder, embed_texts, search_index

# --- Configuration ---
WEIGHTS_FILE = Path("models/fedav_best_model-Hybrid_VGG14_DenseNet121.weights.h5")
FAISS_INDEX_PATH = Path("faiss_index.bin")
META_PATH = Path("stored_reviews.pkl")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
LOCK = threading.Lock()

# default classes (will prefer "classes" from training if you set it in notebook globals)
DEFAULT_CLASSES = ['angry','disgust','fear','happy','neutral','sad','surprise']

# Rich templates (randomized)
TEMPLATES = {
    "angry": [
        "The person looks furious — I’d stay out of their way right now.",
        "Clearly upset, their expression shows strong frustration or annoyance.",
        "That face says it all — something definitely didn’t go as expected.",
        "The subject appears angry, possibly due to a disappointing experience.",
        "They look irritated; not the happiest customer moment."
    ],
    "disgust": [
        "The person appears disgusted — maybe the product didn’t meet expectations.",
        "That’s a look of distaste; clearly unimpressed by what they saw.",
        "Their face shows revulsion, probably due to something unpleasant.",
        "They seem turned off, perhaps reacting to a bad experience.",
        "Visibly disgusted — this review won’t be a positive one."
    ],
    "fear": [
        "They look afraid — possibly anxious about what’s happening.",
        "That’s a fearful expression; uncertainty or concern is evident.",
        "The subject appears scared or startled by something unexpected.",
        "Clearly uneasy, they seem to be dreading what might come next.",
        "There’s visible tension in the face — fear or nervousness detected."
    ],
    "happy": [
        "They look genuinely happy — a satisfied and positive experience!",
        "That’s a big smile — seems like they loved the service.",
        "Clearly delighted, the person radiates joy and positivity.",
        "They seem cheerful and content; probably a great review ahead.",
        "Such a bright expression — pure happiness captured!"
    ],
    "neutral": [
        "The expression is neutral — no strong emotions detected.",
        "Calm and composed — the response could go either way.",
        "No visible reaction, suggesting a balanced opinion.",
        "Neither happy nor sad — just a neutral stance.",
        "A composed face with little emotion; likely a moderate experience"
    ],
    "sad": [
        "The person looks sad — possibly disappointed with the outcome.",
        "A downcast expression, suggesting a negative experience.",
        "They seem sorrowful, maybe reflecting regret or loss.",
        "Clearly upset, their face shows emotional distress.",
        "They look unhappy — perhaps things didn’t go as planned."
    ],
    "surprise": [
        "They look surprised — something caught them off guard!",
        "That’s a shocked expression — possibly an unexpected twist.",
        "The person seems amazed or startled; a surprising moment indeed.",
        "A wide-eyed reaction — pure astonishment or disbelief.",
        "They appear taken aback — maybe pleasantly surprised."
    ]
}

def generate_review_for_label(label: str) -> str:
    key = label.lower()
    if key in TEMPLATES:
        return random.choice(TEMPLATES[key])
    return "The emotion is unclear — no strong reaction detected."

# --- Helpers to get Training globals if present ---
def get_class_list():
    # prefer train_generator mapping if present in notebook globals
    if 'train_generator' in globals() and hasattr(train_generator, 'class_indices'):
        inv = {v:k for k,v in train_generator.class_indices.items()}
        return [inv[i] for i in range(len(inv))]
    if 'classes' in globals():
        return classes
    return DEFAULT_CLASSES

def get_model_target_size():
    if 'target_size' in globals() and isinstance(target_size, tuple):
        return tuple(target_size)
    if 'hybrid_model' in globals() and hasattr(hybrid_model, 'input_shape'):
        ish = hybrid_model.input_shape
        if isinstance(ish, tuple) and len(ish) == 4:
            return (int(ish[1]), int(ish[2]))
    return (48,48)

# --- Streamlit UI & wiring ---
st.set_page_config(page_title="FER → Reviews → FAISS", layout="wide")
st.title("FER → Review Generator → Embed & Store (modular)")

# Sidebar: embedder info
st.sidebar.header("Settings")
st.sidebar.write(f"Embedding model: {EMBED_MODEL_NAME}")

# Load embedder (cached by Streamlit)
@st.cache_resource(show_spinner=False)
def _load_embedder():
    return load_embedder(EMBED_MODEL_NAME)

embedder = _load_embedder()
EMB_DIM = embedder.get_sentence_embedding_dimension()

# Build/load hybrid model
st.sidebar.header("Model")
model_ready = False
hybrid = None
class_list = get_class_list()
num_classes = len(class_list)
input_shape = (get_model_target_size()[0], get_model_target_size()[1], 3)
st.sidebar.write(f"Input shape: {input_shape}, classes: {class_list}")

# If user has hybrid_model available in the same session, prefer it
if 'hybrid_model' in globals():
    hybrid = hybrid_model
    model_ready = True
    st.sidebar.success("Using hybrid_model already in environment.")

# else try to build architecture and load weights file automatically
if not model_ready:
    try:
        hybrid = build_hybrid_vgg14_densenet121(input_shape, num_classes)
        if WEIGHTS_FILE.exists():
            hybrid.load_weights(str(WEIGHTS_FILE))
            st.sidebar.success(f"Loaded weights from {WEIGHTS_FILE}")
        else:
            st.sidebar.info("Weights file not found; architecture built but weights not loaded.")
        model_ready = True
    except Exception as e:
        st.sidebar.error(f"Could not build/load model: {e}")
        model_ready = False

# Upload weights option
uploaded_w = st.sidebar.file_uploader("Upload weights (.h5) (optional)", type=["h5","weights.h5"])
if uploaded_w is not None:
    # save and load
    tmp = Path("models") / f"uploaded_{random.randint(1000,9999)}.weights.h5"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "wb") as f:
        f.write(uploaded_w.getbuffer())
    try:
        if hybrid is None:
            hybrid = build_hybrid_vgg14_densenet121(input_shape, num_classes)
        hybrid.load_weights(str(tmp))
        model_ready = True
        st.sidebar.success("Uploaded weights loaded.")
    except Exception as e:
        st.sidebar.error(f"Failed to load uploaded weights: {e}")

# Initialize/load FAISS index + metadata
meta_list = _load_meta(META_PATH) if META_PATH.exists() else []
index = _load_index(FAISS_INDEX_PATH, EMB_DIM)

st.sidebar.write(f"Stored reviews: {len(meta_list)} (FAISS dim={EMB_DIM})")

# Main area: upload and run pipeline
uploaded = st.file_uploader("Upload a face image (jpg/png). Predict → generate → embed → store", type=["jpg","jpeg","png","bmp"])
if uploaded:
    img = Image.open(io.BytesIO(uploaded.read()))
    st.image(img, caption="Uploaded image", width=280)
    # Preprocess RAW 0..255 (as model was trained)
    tgt = get_model_target_size()
    img_p = img.convert("RGB").resize(tgt)
    arr = np.asarray(img_p).astype("float32")  # raw 0..255

    if not model_ready or hybrid is None:
        st.error("Model not available. Build or load weights via sidebar.")
    else:
        try:
            preds = hybrid.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
            pred_idx = int(np.argmax(preds))
            pred_label = class_list[pred_idx] if pred_idx < len(class_list) else f"class_{pred_idx}"
            pred_conf = float(np.max(preds))
            st.success(f"Predicted: **{pred_label}**  (confidence: {pred_conf:.3f})")
        except Exception as e:
            st.error(f"Prediction error: {e}")
            pred_label = "unknown"
            pred_conf = 0.0

        # Generate review and show
        review = generate_review_for_label(pred_label)
        st.markdown("**Generated review:**")
        st.write(review)

        # Embed + store (thread-safe)
        with st.spinner("Embedding and storing..."):
            emb = embed_texts(embedder, [review], normalize=True)  # shape (1, D)
            with LOCK:
                index.add(emb)
                meta = {"image_name": uploaded.name, "predicted_label": pred_label, "pred_conf": pred_conf, "review": review}
                meta_list.append(meta)
                try:
                    _save_index(index, FAISS_INDEX_PATH)
                    _save_meta(meta_list, META_PATH)
                    st.success("Saved embedding + metadata.")
                except Exception as e:
                    st.error(f"Persisting failed: {e}")

        # Preview last few stored
        st.subheader("Recent stored reviews")
        recent = pd.DataFrame(meta_list[-10:])[["image_name","predicted_label","pred_conf","review"]]
        st.dataframe(recent)

        # quick retrieve demo
        if st.checkbox("Retrieve similar reviews (demo)"):
            q = st.text_input("Query", value=f"Why was the person {pred_label}?")
            if st.button("Run retrieve"):
                q_emb = embed_texts(embedder, [q], normalize=True)
                D, I = search_index(index, q_emb, k=min(5, index.ntotal))
                hits = []
                for dist, idx_id in zip(D[0], I[0]):
                    if idx_id == -1:
                        continue
                    m = meta_list[idx_id]
                    hits.append({"score": float(dist), "label": m["predicted_label"], "review": m["review"]})
                st.json(hits)
else:
    st.info("Upload an image to run the pipeline.")
    if len(meta_list) > 0 and st.button("Show random stored samples"):
        sample = random.sample(meta_list, min(6, len(meta_list)))
        st.dataframe(pd.DataFrame(sample)[["image_name","predicted_label","pred_conf","review"]])

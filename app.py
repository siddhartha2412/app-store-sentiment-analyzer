import re
import pickle
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

# 1. Page Config
st.set_page_config(
    page_title="App Store Review Sentiment Analysis",
    page_icon="📱",
    layout="centered",
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

# 2. Load Artifacts (Cached)
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(ARTIFACTS_DIR / "sentiment_model.keras")
    with open(ARTIFACTS_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(ARTIFACTS_DIR / "label_encoder.pkl", "rb") as f:
        encoder = pickle.load(f)
    with open(ARTIFACTS_DIR / "embedding_lookup.pkl", "rb") as f:
        embedding_lookup = pickle.load(f)
    return model, scaler, encoder, embedding_lookup

model, scaler, encoder, embedding_lookup = load_artifacts()

# 3. Preprocessing (identical to training notebook)
def clean_text(text: str) -> list[str]:
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split()

def sentence_vector(sentence: str) -> tuple[np.ndarray, list[str]]:
    words = clean_text(sentence)
    matched = [w for w in words if w in embedding_lookup]
    if not matched:
        return np.zeros(200, dtype=np.float32), []
    mean_vec = np.mean([embedding_lookup[w] for w in matched], axis=0).astype(np.float32)
    return mean_vec, matched

# 4. UI
st.title("📱 App Store Review Sentiment Analysis")
st.write("Predict whether a mobile app review is **Negative**, **Neutral**, or **Positive** using GloVe 200d embeddings + an Optuna-tuned Neural Network.")

samples = {
    "😊 Positive": "Love this app! Super smooth UI, zero lag, and the new dark mode is awesome.",
    "😐 Neutral": "The app works fine for basic tasks, though the latest update moved some settings around.",
    "😠 Negative": "Constant crashes after the last update. Lost my saved data and customer support never replies!",
}

if "review_input" not in st.session_state:
    st.session_state.review_input = ""

st.caption("Try a sample review:")
cols = st.columns(len(samples))
for col, (label, text) in zip(cols, samples.items()):
    if col.button(label, use_container_width=True):
        st.session_state.review_input = text

review = st.text_area("Enter an App Review", key="review_input", height=130)

if st.button("Predict Sentiment", type="primary", use_container_width=True):
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        vec, matched = sentence_vector(review)
        if not matched:
            st.warning("No words matched the GloVe vocabulary—prediction may be unreliable.")

        probs = model.predict(scaler.transform(vec.reshape(1, -1)), verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        sentiment = str(encoder.inverse_transform([pred_idx])[0])
        confidence = float(probs[pred_idx])

        c1, c2 = st.columns([2, 1])
        with c1:
            if sentiment == "positive":
                st.success(f"😊 Prediction: **{sentiment.capitalize()}**")
            elif sentiment == "neutral":
                st.info(f"😐 Prediction: **{sentiment.capitalize()}**")
            else:
                st.error(f"😠 Prediction: **{sentiment.capitalize()}**")
        with c2:
            st.metric("Confidence", f"{confidence * 100:.2f}%")

        st.subheader("Class Probabilities")
        for label, prob in zip(encoder.classes_, probs):
            p = float(np.clip(prob, 0.0, 1.0))
            st.write(f"**{label.capitalize()}:** {p * 100:.2f}%")
            st.progress(p)

        with st.expander("Preprocessing Details"):
            st.write("**Cleaned tokens:**", clean_text(review))
            st.write("**Matched in GloVe:**", matched)
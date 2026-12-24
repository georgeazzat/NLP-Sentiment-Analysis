"""Streamlit inference app for the trained COVID-19 tweet sentiment models."""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import streamlit as st
import torch
from preprocessing import clean_text, light_clean

ROOT = Path(__file__).resolve().parent
SAVE_DIR = ROOT / "saved_models"
BERT_DIR = SAVE_DIR / "bert_sentiment_model"
LABELS = ["Negative", "Neutral", "Positive"]
MODEL_CHOICES = {
    "BiLSTM": ("keras", "lstm_model.keras"),
    "Simple RNN (baseline)": ("keras", "rnn_model.keras"),
    "DistilBERT": ("bert", None),
}


@st.cache_resource(show_spinner=False)
def load_keras_assets():
    with (SAVE_DIR / "keras_tokenizer.pkl").open("rb") as stream:
        tokenizer = pickle.load(stream)
    with (SAVE_DIR / "sequence_config.json").open(encoding="utf-8") as stream:
        config = json.load(stream)
    with (SAVE_DIR / "label_encoder.pkl").open("rb") as stream:
        encoder = pickle.load(stream)
    return tokenizer, config, [str(item) for item in encoder.classes_]


@st.cache_resource(show_spinner=False)
def load_keras_model(filename: str):
    import tensorflow as tf
    return tf.keras.models.load_model(SAVE_DIR / filename)


@st.cache_resource(show_spinner=False)
def load_bert():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR, local_files_only=True)
    model.eval()
    return tokenizer, model


def model_available(name: str) -> bool:
    kind, filename = MODEL_CHOICES[name]
    if kind == "bert":
        return (BERT_DIR / "config.json").is_file()
    required = [filename, "keras_tokenizer.pkl", "sequence_config.json", "label_encoder.pkl"]
    return all((SAVE_DIR / item).is_file() for item in required)


def predict_keras(text: str, filename: str):
    from tensorflow.keras.utils import pad_sequences
    tokenizer, config, labels = load_keras_assets()
    sequence = tokenizer.texts_to_sequences([clean_text(text)])
    padded = pad_sequences(
        sequence,
        maxlen=int(config["max_len"]),
        padding=config.get("padding", "post"),
        truncating=config.get("truncating", "post"),
    )
    probabilities = np.asarray(load_keras_model(filename).predict(padded, verbose=0)[0], dtype=float)
    return labels, probabilities


def predict_bert(text: str):
    tokenizer, model = load_bert()
    encoded = tokenizer(light_clean(text), return_tensors="pt", truncation=True, max_length=128)
    with torch.inference_mode():
        probabilities = torch.softmax(model(**encoded).logits, dim=-1)[0].cpu().numpy()
    labels = [model.config.id2label.get(i, LABELS[i]) for i in range(len(probabilities))]
    return labels, probabilities


st.set_page_config(page_title="COVID-19 Tweet Sentiment", page_icon="💬", layout="centered")
st.title("💬 COVID-19 Tweet Sentiment Analyzer")
st.caption("Compare a BiLSTM, an optional Simple RNN baseline, and fine-tuned DistilBERT.")

available = [name for name in MODEL_CHOICES if model_available(name)]
if not available:
    st.warning("No trained models are present yet. Run the assignment notebook or train.py first; the saved_models folder will be created automatically.")
    st.stop()

tweet = st.text_area("Tweet or any text", height=130, placeholder="Type a tweet to analyze")
selected = st.selectbox("Model", available)
if st.button("Predict", type="primary"):
    if not tweet.strip():
        st.warning("Type some text first.")
        st.stop()
    kind, filename = MODEL_CHOICES[selected]
    try:
        with st.spinner(f"Running {selected}…"):
            labels, probabilities = predict_keras(tweet, filename) if kind == "keras" else predict_bert(tweet)
        if len(labels) != len(probabilities) or not np.isfinite(probabilities).all():
            raise ValueError("The model returned invalid class probabilities.")
        probabilities = probabilities / probabilities.sum()
        best = int(np.argmax(probabilities))
        st.divider()
        left, right = st.columns(2)
        left.metric("Predicted sentiment", labels[best])
        right.metric("Confidence", f"{probabilities[best]:.1%}")
        st.subheader("Class probabilities")
        st.bar_chart({"Probability": dict(zip(labels, probabilities.tolist()))})
        st.dataframe({"Sentiment": labels, "Probability": [f"{p:.2%}" for p in probabilities]}, hide_index=True)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.info("Confirm that the saved model files match the dependencies and were produced by this project's notebook.")

st.caption("RNN/LSTM use the shared cleaned text, Keras tokenization, and padding. DistilBERT uses its own tokenizer.")

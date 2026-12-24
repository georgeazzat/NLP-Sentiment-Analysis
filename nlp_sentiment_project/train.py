"""Train and evaluate the assignment's RNN, BiLSTM, and DistilBERT models."""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from preprocessing import clean_text, light_clean

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "saved_models"
LABEL_ORDER = ["Negative", "Neutral", "Positive"]
SEED = 42


def find_dataset(explicit_path: str | None = None) -> Path:
    candidates = [Path(explicit_path)] if explicit_path else []
    candidates += [Path("/kaggle/input/covid-19-nlp-text-classification/Corona_NLP_train.csv"),
                   ROOT / "data" / "Corona_NLP_train.csv", ROOT / "Corona_NLP_train.csv"]
    candidates += list(Path("/kaggle/input").glob("**/Corona_NLP_train.csv")) if Path("/kaggle/input").exists() else []
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Put Corona_NLP_train.csv in data/ or pass --data PATH. Kaggle users can attach the COVID-19 NLP Text Classification dataset as input.")


def load_data(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="ISO-8859-1")
    frame = frame.rename(columns={"OriginalTweet": "Text", "Sentiment": "Label"})
    missing = {"Text", "Label"} - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    frame = frame[["Text", "Label"]].dropna().drop_duplicates().copy()
    frame["Text"] = frame["Text"].astype(str)
    frame["Label"] = frame["Label"].astype(str).str.strip()
    frame = frame[frame["Label"].str.casefold() != "irrelevant"]
    mapping = {"Extremely Negative": "Negative", "Negative": "Negative",
               "Neutral": "Neutral", "Positive": "Positive", "Extremely Positive": "Positive"}
    frame["Label"] = frame["Label"].map(mapping)
    frame = frame.dropna(subset=["Label"]).reset_index(drop=True)
    return frame


def evaluate(name, y_true, y_pred, labels, output_dir=OUT):
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    result = {"model": name, "accuracy": float(accuracy), "precision_weighted": float(precision),
              "recall_weighted": float(recall), "f1_weighted": float(f1)}
    print(f"\n{name}: {result}")
    print(classification_report(y_true, y_pred, labels=np.arange(len(labels)), target_names=labels, zero_division=0))
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(labels)))
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name} confusion matrix")
    fig.tight_layout()
    fig.savefig(output_dir / f"{name.lower()}_confusion_matrix.png", dpi=150)
    plt.close(fig)
    return result


def prepare_data(data_path: str | None = None):
    frame = load_data(find_dataset(data_path))
    print("Rows and columns:", frame.shape)
    print(frame.info())
    print("Class counts:\n", frame["Label"].value_counts())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    frame["Label"].value_counts().reindex(LABEL_ORDER).plot.bar(ax=axes[0], title="Sentiment class distribution")
    frame["Text"].str.split().str.len().clip(upper=150).hist(ax=axes[1], bins=30)
    axes[1].set(title="Tweet length (words, clipped at 150)", xlabel="Words", ylabel="Tweets")
    fig.tight_layout()
    fig.savefig(OUT / "eda_distributions.png", dpi=150)
    plt.close(fig)
    encoder = LabelEncoder().fit(LABEL_ORDER)
    y = encoder.transform(frame["Label"])
    print("Label mapping:", dict(zip(encoder.classes_.tolist(), encoder.transform(encoder.classes_).tolist())))
    train_idx, test_idx = train_test_split(np.arange(len(frame)), test_size=0.2, random_state=SEED, stratify=y)
    train_text = frame.iloc[train_idx]["Text"].tolist()
    test_text = frame.iloc[test_idx]["Text"].tolist()
    y_train, y_test = y[train_idx], y[test_idx]
    print("Training set shape:", len(train_idx), "Testing set shape:", len(test_idx))
    return frame, encoder, train_text, test_text, y_train, y_test


def train_recurrent(train_text, test_text, y_train, y_test, encoder, train_rnn=True, epochs=5):
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Embedding, LSTM, SimpleRNN
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import Tokenizer
    tf.keras.utils.set_random_seed(SEED)
    tokenizer = Tokenizer(num_words=30000, oov_token="<OOV>")
    train_clean = [clean_text(text) for text in train_text]
    test_clean = [clean_text(text) for text in test_text]
    tokenizer.fit_on_texts(train_clean)
    max_len = 80
    X_train = pad_sequences(tokenizer.texts_to_sequences(train_clean), maxlen=max_len, padding="post", truncating="post")
    X_test = pad_sequences(tokenizer.texts_to_sequences(test_clean), maxlen=max_len, padding="post", truncating="post")
    vocab_size = min(30000, len(tokenizer.word_index) + 1)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "keras_tokenizer.pkl").open("wb") as stream:
        pickle.dump(tokenizer, stream, protocol=pickle.HIGHEST_PROTOCOL)
    with (OUT / "label_encoder.pkl").open("wb") as stream:
        pickle.dump(encoder, stream, protocol=pickle.HIGHEST_PROTOCOL)
    (OUT / "sequence_config.json").write_text(json.dumps({"max_len": max_len, "padding": "post", "truncating": "post", "num_words": 30000}, indent=2), encoding="utf-8")
    results = []
    specs = [("rnn", SimpleRNN(64))] if train_rnn else []
    specs.append(("lstm", Bidirectional(LSTM(64))))
    for name, recurrent in specs:
        model = Sequential([Embedding(vocab_size, 128, input_length=max_len), recurrent,
                            Dropout(0.4), Dense(64, activation="relu"), Dropout(0.3),
                            Dense(len(encoder.classes_), activation="softmax")])
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)]
        history = model.fit(X_train, y_train, validation_split=0.1, epochs=epochs, batch_size=64,
                            callbacks=callbacks, verbose=1)
        filename = "rnn_model.keras" if name == "rnn" else "lstm_model.keras"
        model.save(OUT / filename)
        probs = model.predict(X_test, verbose=0)
        results.append(evaluate(name.upper(), y_test, probs.argmax(axis=1), encoder.classes_))
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(history.history["loss"], label="train"); axes[0].plot(history.history["val_loss"], label="validation"); axes[0].set_title("Loss"); axes[0].legend()
        axes[1].plot(history.history["accuracy"], label="train"); axes[1].plot(history.history["val_accuracy"], label="validation"); axes[1].set_title("Accuracy"); axes[1].legend()
        fig.tight_layout(); fig.savefig(OUT / f"{name}_training_curves.png", dpi=150); plt.close(fig)
    return results


def train_distilbert(train_text, test_text, y_train, y_test, encoder, epochs=3):
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments)
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    id2label = {int(i): str(label) for i, label in enumerate(encoder.classes_)}
    label2id = {label: i for i, label in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(encoder.classes_), id2label=id2label, label2id=label2id)
    train_ds = Dataset.from_dict({"text": [light_clean(t) for t in train_text], "labels": y_train.tolist()})
    test_ds = Dataset.from_dict({"text": [light_clean(t) for t in test_text], "labels": y_test.tolist()})
    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128)
    train_ds = train_ds.map(tokenize, batched=True, remove_columns=["text"])
    test_ds = test_ds.map(tokenize, batched=True, remove_columns=["text"])
    args = TrainingArguments(output_dir=str(OUT / "bert_checkpoints"), num_train_epochs=epochs,
        learning_rate=2e-5, per_device_train_batch_size=16, per_device_eval_batch_size=32,
        weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="eval_loss", logging_steps=100, report_to="none", seed=SEED)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=test_ds,
                      data_collator=DataCollatorWithPadding(tokenizer=tokenizer))
    trainer.train()
    predictions = trainer.predict(test_ds).predictions.argmax(axis=-1)
    trainer.save_model(str(OUT / "bert_sentiment_model"))
    tokenizer.save_pretrained(str(OUT / "bert_sentiment_model"))
    return evaluate("DISTILBERT", y_test, predictions, encoder.classes_)


def run(data_path=None, train_rnn=True, train_bert=True, epochs=5, bert_epochs=3):
    OUT.mkdir(parents=True, exist_ok=True)
    _, encoder, train_text, test_text, y_train, y_test = prepare_data(data_path)
    results = train_recurrent(train_text, test_text, y_train, y_test, encoder, train_rnn=train_rnn, epochs=epochs)
    if train_bert:
        results.append(train_distilbert(train_text, test_text, y_train, y_test, encoder, epochs=bert_epochs))
    pd.DataFrame(results).to_csv(OUT / "evaluation_results.csv", index=False)
    print("Saved models, plots, and evaluation_results.csv in", OUT)
    print("RNN limitations: short memory and vanishing gradients can make long-range word dependencies harder to learn.")
    print("LSTM gates preserve useful context better than a SimpleRNN; DistilBERT uses bidirectional contextual attention and pretrained language representations.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Path to Corona_NLP_train.csv")
    parser.add_argument("--skip-rnn", action="store_true", help="Skip the optional Simple RNN baseline")
    parser.add_argument("--skip-bert", action="store_true", help="Skip DistilBERT fine tuning")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--bert-epochs", type=int, default=3)
    options = parser.parse_args()
    run(options.data, not options.skip_rnn, not options.skip_bert, options.epochs, options.bert_epochs)

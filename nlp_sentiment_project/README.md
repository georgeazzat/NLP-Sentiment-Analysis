# COVID-19 Tweet Sentiment Analysis

This repository contains the code and notebook for the NLP sentiment assignment. It maps the source labels into **Negative**, **Neutral**, and **Positive**, trains a Simple RNN baseline and BiLSTM, fine-tunes DistilBERT, saves artifacts, and serves the saved models through Streamlit.

## Repository contents

```text
app.py                 Streamlit inference app
preprocessing.py       Shared recurrent-model text cleaning
train.py               Training, evaluation, plots, and model export
notebooks/assignment.ipynb
requirements.txt
```

Training produces `saved_models/` with the Keras models, tokenizer, label encoder, sequence configuration, DistilBERT model/tokenizer, evaluation CSV, and confusion-matrix/training plots. Model weights are generated from the dataset and are intentionally not committed in this source bundle.

## Dataset

Use the [COVID-19 NLP Text Classification dataset](https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification). Attach it to a Kaggle notebook, or download `Corona_NLP_train.csv` and place it in `data/`. The loader uses `encoding="ISO-8859-1"` and accepts the source columns `OriginalTweet` and `Sentiment`.

## Install and train

Use Python 3.10 or 3.11. From this directory:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train.py --data data/Corona_NLP_train.csv
```

On Kaggle, add the dataset under **Add Input**, upload this repository as a dataset or notebook files, and run `notebooks/assignment.ipynb`. `train.py` searches Kaggle's `/kaggle/input/` paths automatically when no `--data` is passed. Full DistilBERT fine-tuning can take a while and needs accelerator memory; the recurrent baselines can be run first with `python train.py --skip-bert`.

The training pipeline performs the required cleaning, label mapping, stratified train/test split, metrics, and plots. It writes evaluation output to `saved_models/evaluation_results.csv`. The chosen best model must be determined from these measured results after training; the project does not claim a winner before the run.

## Run the app

After training, start the app from this directory:

```bash
python -m streamlit run app.py
```

The dropdown shows only models whose required artifacts are present. The app works with any subset of trained model files. Without saved weights, it gives a clear instruction to train first.

## Label mapping and preprocessing

- `Extremely Negative` and `Negative` become `Negative`.
- `Neutral` stays `Neutral`.
- `Positive` and `Extremely Positive` become `Positive`.
- `Irrelevant`, missing rows, and duplicate rows are removed.
- RNN/LSTM use lowercase cleaned text, URL/HTML/mention removal, hashtag-word retention, contraction expansion, punctuation/number removal, stopword removal that preserves `not`, `no`, `nor`, and `never`, and lemmatization when the NLTK WordNet resource is installed.
- DistilBERT receives lightly cleaned original text and its own tokenizer output.

The shared preprocessing module is imported by both training and inference to keep their transformations aligned. If NLTK corpora are unavailable, it uses a built-in English stopword fallback and leaves tokens unlemmatized. To enable WordNet lemmatization locally:

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

## Windows TensorFlow note

TensorFlow 2.10.1 is the last version with native Windows support and needs Python 3.10 or older. For newer Python versions, run the training workflow in WSL2, Docker, or Kaggle. The Streamlit app can run natively on Windows using Python 3.10 and the pinned TensorFlow dependency.

## Interpretation

The evaluation CSV and plots provide the results needed for the assignment report. Compare weighted precision, recall, F1, accuracy, and the confusion matrices before stating which model performed best. A Simple RNN can struggle with long-range dependencies because gradients may vanish through many time steps. LSTM gates help preserve useful context. DistilBERT uses pretrained contextual representations and self-attention, so it can interpret a token using its surrounding words in both directions.

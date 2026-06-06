"""
sentiment.py

IndoBERT Sentiment Prediction Module
"""

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# =====================================================
# LOAD MODEL
# =====================================================

import os

# Resolve absolute path to the model directory
_current_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.abspath(os.path.join(_current_dir, "..", "..", "models", "indobert_sentiment_binary"))


try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
except Exception as e:
    raise FileNotFoundError(
        f"\n[ERROR] Model sentiment IndoBERT tidak ditemukan di: {MODEL_PATH}\n"
        "Untuk menjalankan sistem, pastikan:\n"
        "1. Anda telah melatih/menyimpan model sentiment via Jupyter Notebook '05_indobert_finetuning.ipynb'\n"
        "2. ATAU copy folder 'indobert_sentiment_binary' yang sudah dilatih ke dalam direktori 'models/'\n"
        f"Original error: {e}"
    )

# =====================================================
# LABEL MAPPING
# =====================================================

LABEL_MAPPING = {
    0: "negative",
    1: "positive"
}

# =====================================================
# SINGLE PREDICTION
# =====================================================

def predict_sentiment(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = (
            torch.softmax(
                outputs.logits,
                dim=1
            )
        )

        prediction = (
            torch.argmax(
                probabilities,
                dim=1
            ).item()
        )

        confidence = (
            probabilities[0][prediction]
            .item()
        )

    return {
        "label":
            LABEL_MAPPING[prediction],

        "confidence":
            round(
                confidence,
                4
            )
    }

# =====================================================
# BATCH PREDICTION
# =====================================================

def predict_dataframe(
    df,
    text_column="clean_review"
):

    sentiments = []

    confidences = []

    for text in df[text_column]:

        result = predict_sentiment(text)

        sentiments.append(
            result["label"]
        )

        confidences.append(
            result["confidence"]
        )

    df = df.copy()

    df["sentiment_pred"] = sentiments

    df["confidence"] = confidences

    return df
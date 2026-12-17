"""RT2/RT3 (optional extension): the question-type classifier behind the stub's interface,
classify(question) -> {"type", "probs"}. src/train_classifier.py saves the model with the better dev
macro-F1 and names it in checkpoints/qtype_choice.txt ("tfidf" or "bilstm").

The frozen agent keeps "classify" in config.USE_STUBS, so its test numbers stay reproducible; the v2 agent's
answer step does not use the type, so switching it on would only label the trace."""
from __future__ import annotations

import os

import numpy as np

LABELS = ["extractive", "abstractive", "boolean", "none"]
_MODEL, _KIND = None, None


def _load():
    global _MODEL, _KIND
    _KIND = open("checkpoints/qtype_choice.txt", encoding="utf-8").read().strip()
    if _KIND == "tfidf":
        import joblib
        _MODEL = joblib.load("checkpoints/qtype_tfidf.joblib")
    else:
        os.environ.setdefault("KERAS_BACKEND", "tensorflow")
        import keras
        _MODEL = keras.models.load_model("checkpoints/qtype_bilstm.keras")


def classify(question: str) -> dict:
    if _MODEL is None:
        _load()
    if _KIND == "tfidf":
        labels, probs = list(_MODEL.classes_), _MODEL.predict_proba([question])[0]
    else:
        import tensorflow as tf                 # Keras takes text as a TensorFlow string tensor
        labels, probs = LABELS, np.asarray(_MODEL(tf.constant([[question]]), training=False))[0]
    return {"type": labels[int(np.argmax(probs))], "probs": {k: round(float(v), 4) for k, v in zip(labels, probs)}}

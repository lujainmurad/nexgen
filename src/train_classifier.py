"""RT2 and RT3 (optional extensions): predict a question's answer type (extractive, abstractive, boolean,
none) from its text alone. RT2: TF-IDF + logistic regression with class weights, C chosen by 5-fold
cross-validation grouped by paper. RT3: a Keras BiLSTM with class weights and early stopping (validation on
10% of the train papers). Both are compared with the majority class on the dev set, by macro-F1.

    python src/train_classifier.py                      # both; the BiLSTM needs TensorFlow (Colab has it)
    python src/train_classifier.py --models tfidf

Writes results/rt2_rt3_classifier.csv, figures/qtype_confusion_*.png, and both models to checkpoints/,
with the one with the better dev macro-F1 named in checkpoints/qtype_choice.txt for src/classify.py."""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score

from data import load_tables

LABELS = ["extractive", "abstractive", "boolean", "none"]


def tfidf(tr: pd.DataFrame, dv: pd.DataFrame):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import make_pipeline

    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(class_weight="balanced", max_iter=2000))
    grid = GridSearchCV(pipe, {"logisticregression__C": [0.3, 1, 3, 10]}, scoring="f1_macro", cv=GroupKFold(n_splits=5))
    grid.fit(tr.question, tr.answer_type, groups=tr.paper_id)
    joblib.dump(grid.best_estimator_, "checkpoints/qtype_tfidf.joblib")
    return grid.predict(dv.question), f"C={grid.best_params_['logisticregression__C']}"


def bilstm(tr: pd.DataFrame, dv: pd.DataFrame):
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    import keras
    import tensorflow as tf
    from sklearn.utils.class_weight import compute_class_weight

    keras.utils.set_random_seed(42)
    rng = np.random.default_rng(42)
    papers = tr.paper_id.unique()
    val_papers = set(rng.choice(papers, size=max(1, len(papers) // 10), replace=False))
    is_val = tr.paper_id.isin(val_papers).values
    questions = tr.question.tolist()
    x_tr = tf.constant([q for q, v in zip(questions, is_val) if not v])[:, None]    # one string per row
    x_val = tf.constant([q for q, v in zip(questions, is_val) if v])[:, None]
    y_all = tr.answer_type.map(LABELS.index).values
    y_tr, y_val = y_all[~is_val], y_all[is_val]
    vectorize = keras.layers.TextVectorization(max_tokens=20000, output_sequence_length=40)
    vectorize.adapt(x_tr[:, 0])
    inputs = keras.Input(shape=(1,), dtype="string")
    x = keras.layers.Embedding(input_dim=20000, output_dim=128, mask_zero=True)(vectorize(inputs))
    x = keras.layers.Dropout(0.3)(keras.layers.Bidirectional(keras.layers.LSTM(64))(x))
    model = keras.Model(inputs, keras.layers.Dense(len(LABELS), activation="softmax")(x))
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    weights = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
    history = model.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=30, batch_size=32, verbose=2,
                        class_weight={int(c): float(w) for c, w in zip(np.unique(y_tr), weights)},
                        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                                 restore_best_weights=True)])
    model.save("checkpoints/qtype_bilstm.keras")
    probs = model.predict(tf.constant(dv.question.tolist())[:, None], verbose=0)
    return [LABELS[i] for i in probs.argmax(axis=1)], f"{len(history.history['loss'])} epochs"


def main(models=("tfidf", "bilstm")) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs("checkpoints", exist_ok=True); os.makedirs("figures", exist_ok=True)
    _, tr = load_tables("train")
    _, dv = load_tables("dev")
    majority = tr.answer_type.value_counts().idxmax()
    rows = [{"model": f"majority class ({majority})", "setting": "",
             "dev macro-F1": round(f1_score(dv.answer_type, [majority] * len(dv), average="macro"), 3),
             "dev accuracy": round(accuracy_score(dv.answer_type, [majority] * len(dv)), 3)}]
    for name in models:
        pred, setting = (tfidf if name == "tfidf" else bilstm)(tr, dv)
        rows.append({"model": {"tfidf": "TF-IDF + logistic regression (RT2)", "bilstm": "Keras BiLSTM (RT3)"}[name],
                     "setting": setting, "dev macro-F1": round(f1_score(dv.answer_type, pred, average="macro"), 3),
                     "dev accuracy": round(accuracy_score(dv.answer_type, pred), 3),
                     **{f"F1 {k}": round(v, 3) for k, v in zip(LABELS, f1_score(dv.answer_type, pred, labels=LABELS,
                                                                                average=None, zero_division=0))}})
        ConfusionMatrixDisplay.from_predictions(dv.answer_type, pred, labels=LABELS, normalize="true", values_format=".2f")
        plt.title(rows[-1]["model"]); plt.tight_layout(); plt.savefig(f"figures/qtype_confusion_{name}.png", dpi=150)
        plt.close("all")
    df = pd.DataFrame(rows)
    best = df.iloc[1:]["dev macro-F1"].idxmax() if len(df) > 1 else None
    if best is not None:
        with open("checkpoints/qtype_choice.txt", "w") as f:
            f.write(models[best - 1])
    df.to_csv("results/rt2_rt3_classifier.csv", index=False)
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["tfidf", "bilstm"], choices=["tfidf", "bilstm"])
    main(tuple(ap.parse_args().models))

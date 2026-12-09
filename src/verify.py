"""GA2: verify an answer against the paragraphs it cites using NLI."""

from __future__ import annotations

from functools import lru_cache

MODEL_NAME = "cross-encoder/nli-deberta-v3-base"
DEFAULT_THRESHOLD = 0.5


@lru_cache(maxsize=1)
def _load_model():
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(MODEL_NAME, max_length=512)
    labels = {label.casefold(): index for index, label in model.config.id2label.items()}
    # Some model revisions use generic LABEL_n names. The model card puts entailment at 1.
    return model, labels.get("entailment", 1)


def claim(question: str, answer: str) -> str:
    """Give short answers (including Yes/No) the context of their question."""
    answer = answer.strip()
    if len(answer.split()) >= 6:
        return answer
    return f"{question.strip().rstrip('?')}? {answer.rstrip('.')}."


def verify(answer_text: str, cited: list[dict], threshold: float | None = None) -> dict:
    """Return whether any cited paragraph entails the claim and the highest score."""
    hypothesis = answer_text.strip()
    if not hypothesis or hypothesis.casefold().rstrip(".") == "unanswerable":
        return {"supported": False, "score": 0.0}

    pairs = [(passage["text"], hypothesis) for passage in cited if passage["text"].strip()]
    if not pairs:
        return {"supported": False, "score": 0.0}

    model, entailment_index = _load_model()
    probabilities = model.predict(pairs, apply_softmax=True, show_progress_bar=False)
    score = max(float(row[entailment_index]) for row in probabilities)
    cutoff = DEFAULT_THRESHOLD if threshold is None else threshold
    return {"supported": score >= cutoff, "score": round(score, 4)}

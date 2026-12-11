"""Cross-encoder reranking (TQ2 compares models, LH13 fine-tunes, TQ4 finalises).
rerank() keeps the stub's inputs and outputs: Passage dicts in, the same dicts plus
"rerank_score" out, best first, top_n kept."""
from __future__ import annotations

import config

_MODELS = {}


def load(name: str | None = None):
    from sentence_transformers import CrossEncoder

    name = name or config.RERANKER
    if name not in _MODELS:
        _MODELS[name] = CrossEncoder(name, max_length=512)
    return _MODELS[name]


def rerank(question: str, passages: list[dict], top_n: int = 5, model=None) -> list[dict]:
    if not passages:
        return []
    model = model or load()
    scores = model.predict([(question, p["text"]) for p in passages], batch_size=32, show_progress_bar=False)
    ranked = [{**p, "rerank_score": float(s)} for p, s in zip(passages, scores)]
    ranked.sort(key=lambda p: p["rerank_score"], reverse=True)
    return ranked[:top_n]

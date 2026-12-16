"""Stand-ins with the exact inputs and outputs of every module. Import these until the real module
exists, then switch one import line. Each real module must keep these names and shapes."""
from __future__ import annotations

# A Passage is a dict: {"para_id": str, "text": str, "section": str, "score": float}
# After reranking it also has "rerank_score": float.


def retrieve(paper_id: str, query: str, k: int = 20) -> list[dict]:
    """Ahmad + Tasneem (src/retrieval.py): hybrid BM25 + dense, top k passages of ONE paper."""
    return [{"para_id": f"{paper_id}::{i}", "text": f"stub paragraph {i}", "section": "Stub", "score": 1.0 / (i + 1)}
            for i in range(k)]


def rerank(question: str, passages: list[dict], top_n: int = 5) -> list[dict]:
    """Tasneem (src/rerank.py): cross-encoder scores, best first, top_n kept."""
    return [{**p, "rerank_score": p["score"]} for p in passages][:top_n]


def classify(question: str) -> dict:
    """Randa (src/classify.py): answer type and probabilities."""
    return {"type": "extractive", "probs": {"extractive": 0.5, "abstractive": 0.2, "boolean": 0.2, "none": 0.1}}


def answer(question: str, passages: list[dict], answer_type: str | None = None) -> dict:
    """Ghalib (src/generate.py): answer text and the para_ids it cites."""
    return {"answer": "stub answer", "cited_ids": [passages[0]["para_id"]] if passages else []}


def verify(answer_text: str, cited: list[dict]) -> dict:
    """Randa (src/verify.py): is the answer supported by its cited passages?"""
    return {"supported": True, "score": 1.0}


def run_agent(paper_id: str, question: str) -> dict:
    """Lojain (src/agent.py): the whole workflow. The API and interface call only this."""
    return {"answer": "Unanswerable", "evidence": [], "abstained": True, "question_type": "none", "trace": ["stub"]}


def score(predictions_jsonl: str, gold_json: str) -> dict:
    """Marian (src/evaluate.py): official Answer F1 and Evidence F1, abstention P/R/F1."""
    return {"Answer F1": 0.0, "Evidence F1": 0.0, "abstention_f1": 0.0}

"""AA1: which embedding model retrieves best? The full dev set, dense alone and fused with BM25 by RRF
(as the system does). Each model is used the way its model card says; all-mpnet-base-v2 is a fourth row
next to the guide's three.

    python src/embed_compare.py          # a T4 takes about 10 minutes for the four models

Writes results/aa1_embedding_comparison.csv. The frozen system keeps config.DENSE_MODEL: changing it
would change every number measured since the freeze, including the held-out test run."""
from __future__ import annotations

import time

import pandas as pd

import config
from data import load_tables
from eval_retrieval import gold_sets, retrieval_metrics
from retrieval import BM25Retriever, DenseRetriever, bm25_tokenizer, rrf

MODELS = {   # name: (model id, query prefix, passage prefix)
    "all-MiniLM-L6-v2": ("sentence-transformers/all-MiniLM-L6-v2", "", ""),
    "all-mpnet-base-v2": ("sentence-transformers/all-mpnet-base-v2", "", ""),
    "bge-base-en-v1.5": ("BAAI/bge-base-en-v1.5", "Represent this sentence for searching relevant passages: ", ""),
    "e5-base-v2": ("intfloat/e5-base-v2", "query: ", "passage: "),
}
METRICS = ("R@1", "R@5", "R@20", "MRR")


def dense_and_hybrid(dense: DenseRetriever, qs: pd.DataFrame, gold: dict, bm_runs: dict) -> dict:
    """Dense and hybrid (BM25 + dense, RRF) retrieval metrics for one dense retriever."""
    qv = dense.encode_questions(qs.question.tolist())
    d_runs = {q.question_id: dense.rank(q.paper_id, q_vec=v) for q, v in zip(qs.itertuples(), qv)}
    md = retrieval_metrics({k: [p for p, _ in v] for k, v in d_runs.items()}, gold)
    mh = retrieval_metrics({k: [p for p, _ in rrf([bm_runs[k], v], config.RRF_K, config.RRF_WEIGHTS)]
                            for k, v in d_runs.items()}, gold)
    return {**{f"dense {m}": md[m] for m in METRICS}, **{f"hybrid {m}": mh[m] for m in METRICS},
            "questions": md["n_questions"]}


def setup(split: str = "dev"):
    """The split's paragraphs, its questions that have gold evidence, the gold sets and the BM25 rankings."""
    paras, qs = load_tables(split)
    gold, _ = gold_sets(qs, paras)
    qs = qs[qs.question_id.isin(gold)]
    bm = BM25Retriever(paras, config.BM25_K1, config.BM25_B, bm25_tokenizer(config.BM25_STEM))
    return paras, qs, gold, {q.question_id: bm.rank(q.paper_id, q.question) for q in qs.itertuples()}


def main() -> pd.DataFrame:
    paras, qs, gold, bm_runs = setup("dev")
    rows = []
    for name, (model_id, qp, pp) in MODELS.items():
        started = time.time()
        dense = DenseRetriever(paras, model_name=model_id, query_prefix=qp, passage_prefix=pp)
        minutes = (time.time() - started) / 60
        rows.append({"model": name, "dim": dense.index.d, **dense_and_hybrid(dense, qs, gold, bm_runs),
                     "index minutes": round(minutes, 2)})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/aa1_embedding_comparison.csv", index=False)
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    main()

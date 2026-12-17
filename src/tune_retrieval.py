"""TQ1 and TQ2 (Tasneem): BM25 and fusion tuning, and the pretrained rerankers, on the full dev set, with the
shared retrieval code and the shared metrics (src/retrieval.py, src/eval_retrieval.py), so every number is
comparable with the baselines of notebook 02 and the reranker decision of notebook 04.

    python src/tune_retrieval.py            # a GPU makes the dense ranks and the rerankers fast

Writes results/tq1_bm25_tuning.csv, results/tq1_fusion_tuning.csv and results/tq2_rerankers.csv. Nothing here
changes config.py: the system was frozen (LH8, tag v1.0-frozen) before these results were in."""
from __future__ import annotations

import itertools
import os
import time

import pandas as pd

import config
from data import load_tables
from eval_retrieval import gold_sets, retrieval_metrics
from retrieval import BM25Retriever, bm25_tokenizer, hybrid, rrf

K1, B, STEM = (1.2, 1.5, 2.0), (0.3, 0.5, 0.75, 1.0), (False, True)
RRF_KS, WEIGHTS = (10, 30, 60, 100), (None, (0.6, 0.4), (0.4, 0.6))        # weights: (BM25, dense)
RERANKERS = {"MiniLM-L6, ms-marco (pretrained)": "cross-encoder/ms-marco-MiniLM-L6-v2",
             "bge-reranker-base (pretrained)": "BAAI/bge-reranker-base",
             "MiniLM-L6, fine-tuned on QASPER (LH13)": "checkpoints/reranker-final"}


def bm25_grid(paras: pd.DataFrame, qs: pd.DataFrame, gold: dict) -> pd.DataFrame:
    """Every (k1, b, stemming) setting ranks every paragraph of the asked paper."""
    rows = []
    for k1, b, stem in itertools.product(K1, B, STEM):
        bm = BM25Retriever(paras, k1=k1, b=b, tokenizer=bm25_tokenizer(stem))
        runs = {q.question_id: [p for p, _ in bm.rank(q.paper_id, q.question)]
                for q in qs.itertuples() if q.question_id in gold}
        rows.append({"k1": k1, "b": b, "stemming": stem, **retrieval_metrics(runs, gold)})
    return pd.DataFrame(rows).sort_values("MRR", ascending=False, ignore_index=True)


def fusion_grid(qs: pd.DataFrame, gold: dict) -> pd.DataFrame:
    """RRF's k and the weight of each ranking, with the frozen BM25 and dense retrievers."""
    h = hybrid()
    bm, de = {}, {}
    for q in qs.itertuples():
        if q.question_id in gold:
            bm[q.question_id] = h.bm25.rank(q.paper_id, q.question)
            de[q.question_id] = h.dense.rank(q.paper_id, q.question)
    ids = lambda runs: {qid: [p for p, _ in r] for qid, r in runs.items()}
    rows = [{"ranking": "BM25 only", **retrieval_metrics(ids(bm), gold)},
            {"ranking": "dense only", **retrieval_metrics(ids(de), gold)}]
    for k, w in itertools.product(RRF_KS, WEIGHTS):
        fused = {qid: rrf([bm[qid], de[qid]], k=k, weights=w) for qid in bm}
        name = f"RRF k={k}" + ("" if w is None else f", weights BM25 {w[0]} / dense {w[1]}")
        rows.append({"ranking": name, **retrieval_metrics(ids(fused), gold)})
    return pd.DataFrame(rows)


def rerankers(qs: pd.DataFrame, gold: dict) -> pd.DataFrame:
    """Each cross-encoder reorders the same hybrid top RETRIEVE_K of every dev question."""
    from sentence_transformers import CrossEncoder

    h = hybrid()
    cands = {q.question_id: (q.question, h(q.paper_id, q.question, config.RETRIEVE_K))
             for q in qs.itertuples() if q.question_id in gold}
    rows = [{"reranker": "none (hybrid order)",
             **retrieval_metrics({qid: [p["para_id"] for p in c] for qid, (_, c) in cands.items()}, gold)}]
    for name, path in RERANKERS.items():
        if not (path.startswith(("cross-encoder/", "BAAI/")) or os.path.isdir(path)):
            print("skipped (not on this machine):", path)
            continue
        model, started, runs = CrossEncoder(path, max_length=512), time.time(), {}
        for qid, (question, c) in cands.items():
            scores = model.predict([(question, p["text"]) for p in c], batch_size=32, show_progress_bar=False)
            runs[qid] = [p["para_id"] for _, p in sorted(zip(scores, c), key=lambda x: -x[0])]
        rows.append({"reranker": name, **retrieval_metrics(runs, gold),
                     "seconds per question": round((time.time() - started) / len(cands), 3)})
    return pd.DataFrame(rows)


def main() -> dict[str, pd.DataFrame]:
    paras, qs = load_tables("dev")
    gold, _ = gold_sets(qs, paras)
    out = {"tq1_bm25_tuning": bm25_grid(paras, qs, gold), "tq1_fusion_tuning": fusion_grid(qs, gold),
           "tq2_rerankers": rerankers(qs, gold)}
    for name, df in out.items():
        df.to_csv(f"results/{name}.csv", index=False)
        print(name, "\n", df.head(12).to_string(index=False), "\n")
    return out


if __name__ == "__main__":
    main()

"""AA5 and TQ5: the retrieval-only rows of the test ablation (no LLM). BM25, dense and hybrid (AA5) and
hybrid + the fine-tuned reranker (TQ5), each searching only the asked paper, with the frozen settings in
config.py. Recall@K, Hit@K and MRR, plus the official Evidence F1 with the top 1 and top 2 paragraphs as the
evidence, as for the dev baselines (B6). Run once; nothing is tuned on these numbers.

    python src/test_retrieval_rows.py

Writes results/test_retrieval_rows.csv and results/test_retrieval_rankings.jsonl (each row's top 20 per
question, which TQ6 reads)."""
from __future__ import annotations

import json
import os
import tempfile

import pandas as pd

import config
from data import load_tables
from eval_retrieval import gold_sets, retrieval_metrics, write_predictions
from evaluate import GOLD, score
from rerank import rerank
from retrieval import hybrid

ROWS = ["bm25", "dense", "hybrid", "hybrid+rerank"]


def rankings(qs: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    """BM25 and dense rank every paragraph of the paper; hybrid keeps its RETRIEVE_K candidates, which the
    reranker reorders (the system then shows the LLM the first TOP_N)."""
    h, runs = hybrid(), {r: {} for r in ROWS}
    for q in qs.itertuples():
        candidates = h(q.paper_id, q.question, config.RETRIEVE_K)
        runs["bm25"][q.question_id] = [p for p, _ in h.bm25.rank(q.paper_id, q.question)]
        runs["dense"][q.question_id] = [p for p, _ in h.dense.rank(q.paper_id, q.question)]
        runs["hybrid"][q.question_id] = [p["para_id"] for p in candidates]
        runs["hybrid+rerank"][q.question_id] = [p["para_id"] for p in rerank(q.question, candidates, config.RETRIEVE_K)]
    return runs


def main() -> pd.DataFrame:
    paras, qs = load_tables("test")
    gold, _ = gold_sets(qs, paras)
    runs = rankings(qs)
    table = []
    with tempfile.TemporaryDirectory() as tmp:
        for row in ROWS:
            m = retrieval_metrics(runs[row], gold)
            for n in (1, 2):
                path = os.path.join(tmp, f"{row}_top{n}.jsonl")
                write_predictions(path, runs[row], paras, qs, top_n=n)
                m[f"Evidence F1 top{n}"] = score(path, GOLD.format(split="test"))["Evidence F1"]
            table.append({"row": row, **m})
    df = pd.DataFrame(table)
    df.to_csv("results/test_retrieval_rows.csv", index=False)
    with open("results/test_retrieval_rankings.jsonl", "w", encoding="utf-8") as f:
        for row in ROWS:
            for qid, ranked in runs[row].items():
                f.write(json.dumps({"row": row, "question_id": qid, "top20": ranked[:config.RETRIEVE_K]}) + "\n")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    main()

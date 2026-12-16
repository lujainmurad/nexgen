"""LH3: BM25 hard negatives for the reranker fine-tuning (LH13), built from the TRAIN split only.

train_pairs.parquet: one row per (question, gold paragraph, hard negative) with columns
    query, positive, negative, paper_id, question_id.
    LH13's training turns each row into (query, positive, 1) and (query, negative, 0);
    Ahmad's optional bi-encoder fine-tuning (AA2) can use the rows as they are.
dev_rerank.jsonl: one line per dev question with gold evidence:
    {"query", "positive": [gold texts], "documents": [hybrid top-20 texts]},
    the format of CrossEncoderRerankingEvaluator with always_rerank_positives=False.

A hard negative is a paragraph from the SAME paper that BM25 ranks high but no annotator
marked as evidence (the action plan's BM25 hard negatives). The single highest-ranked one is skipped, because QASPER's
annotators marked minimal evidence and that paragraph is the likeliest to be an unmarked answer."""
from __future__ import annotations

import json
import random

import pandas as pd

from eval_retrieval import gold_sets


def build_pairs(paras: pd.DataFrame, qs: pd.DataFrame, rank, n_neg: int = 3, skip: int = 1, pool: int = 20,
                seed: int = 42) -> pd.DataFrame:
    """rank(paper_id, question) -> [(para_id, score)] best first: BM25Retriever.rank."""
    rng = random.Random(seed)
    text_of = dict(zip(paras.para_id, paras.text))
    gold, stats = gold_sets(qs, paras)
    print("evidence match:", stats)
    rows = []
    for q in qs.itertuples():
        if q.question_id not in gold:
            continue                                    # unanswerable, or evidence not found in the text
        positives = sorted(set().union(*gold[q.question_id]))
        ranked = [pid for pid, _ in rank(q.paper_id, q.question)]
        candidates = [pid for pid in ranked if pid not in positives][skip:pool]
        if not candidates:
            continue
        for pos in positives:
            for neg in rng.sample(candidates, min(n_neg, len(candidates))):
                rows.append({"query": q.question, "positive": text_of[pos], "negative": text_of[neg],
                             "paper_id": q.paper_id, "question_id": q.question_id})
    return pd.DataFrame(rows)


def build_dev_rerank(paras: pd.DataFrame, qs: pd.DataFrame, retrieve, path: str, k: int = 20) -> int:
    """retrieve(paper_id, question, k) -> Passage dicts (HybridRetriever). Returns the number of lines."""
    text_of = dict(zip(paras.para_id, paras.text))
    gold, _ = gold_sets(qs, paras)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for q in qs.itertuples():
            if q.question_id not in gold:
                continue
            docs = [p["text"] for p in retrieve(q.paper_id, q.question, k)]
            positives = [text_of[pid] for pid in sorted(set().union(*gold[q.question_id]))]
            f.write(json.dumps({"query": q.question, "positive": positives, "documents": docs,
                                "question_id": q.question_id}) + "\n")
            n += 1
    return n

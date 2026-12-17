"""MW7: the final test tables. Each test predictions file is scored once more with src/evaluate.py (the
official QASPER scorer, no --only_predicted), with all gold evidence and with text-only evidence, and joined with
the retrieval-only rows (AA5/TQ5, results/test_retrieval_rows.csv) into one table.

    python src/final_tables.py

Writes results/final_test_results.csv and results/final_combined_results.csv; each scoring is logged in
results/log.csv."""
from __future__ import annotations

import os

import pandas as pd

from evaluate import GOLD, log, score

SYSTEMS = {"v2.2 agent (final system)": "results/test_v22_agent.jsonl",
           "frozen v1 agent": "results/test_v1_agent.jsonl",
           "plain RAG (no agent)": "results/test_v1_no_agent.jsonl"}
RETRIEVAL = {"bm25": "BM25 only", "dense": "dense only (MiniLM)", "hybrid": "hybrid (BM25 + dense, RRF)",
             "hybrid+rerank": "hybrid + fine-tuned reranker"}


def main() -> pd.DataFrame:
    rows = []
    for name, path in SYSTEMS.items():
        for text_only in (False, True):
            r = score(path, GOLD.format(split="test"), text_evidence_only=text_only)
            log(path, "test", r, "MW7 final, text-only evidence" if text_only else "MW7 final")
            rows.append({"system": name, "gold evidence": "text only" if text_only else "all", **r})
    final = pd.DataFrame(rows)
    final.to_csv("results/final_test_results.csv", index=False)

    retrieval = (pd.read_csv("results/test_retrieval_rows.csv").to_dict("records")
                 if os.path.exists("results/test_retrieval_rows.csv") else [])
    combined = [{"system": RETRIEVAL[r["row"]], "LLM": "none", "Answer F1": None, "Evidence F1": r["Evidence F1 top2"],
                 "evidence shown": "top 2 paragraphs", "R@5": r["R@5"], "MRR": r["MRR"]} for r in retrieval]
    for r in final[final["gold evidence"] == "all"].to_dict("records"):
        combined.append({"system": r["system"], "LLM": "Gemini 3.5 Flash-Lite", "Answer F1": r["Answer F1"],
                         "Evidence F1": r["Evidence F1"], "evidence shown": "cited paragraphs"})
    pd.DataFrame(combined).to_csv("results/final_combined_results.csv", index=False)
    print(final.to_string(index=False))
    return final


if __name__ == "__main__":
    main()

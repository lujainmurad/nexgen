"""MW4: the ablation. Rows: bm25, dense, hybrid (top 5 of each), hybrid+rerank (plain RAG), agent.
    python src/ablation.py --split dev --mini          # 300 dev_mini questions, all rows
Files: results/ablation_{split}_{row}.jsonl (resumable) and results/ablation_{split}.csv."""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd
from tqdm import tqdm

import config
import retrieval
from data import load_tables
from evaluate import GOLD, score
from generate import answer
from rerank import rerank

ROWS = ["bm25", "dense", "hybrid", "hybrid+rerank", "agent"]


def evidence(row: str, paper_id: str, question: str) -> list[dict]:
    h = retrieval.hybrid()
    as_passages = lambda ranked: [{"para_id": p, "text": h.text[p], "section": h.section[p], "score": s}
                                  for p, s in ranked[:config.TOP_N]]
    if row == "bm25":
        return as_passages(h.bm25.rank(paper_id, question))
    if row == "dense":
        return as_passages(h.dense.rank(paper_id, question))
    if row == "hybrid":
        return h(paper_id, question, config.TOP_N)
    return rerank(question, h(paper_id, question, config.RETRIEVE_K), config.TOP_N)


def run_row(row: str, qs: pd.DataFrame, path: str) -> None:
    if row == "agent":
        from agent import run_agent
    done = set()
    if os.path.exists(path):
        done = {json.loads(x)["question_id"] for x in open(path, encoding="utf-8") if x.strip()}
    with open(path, "a", encoding="utf-8") as f:
        for q in tqdm(qs.itertuples(), total=len(qs), desc=row):
            if q.question_id in done:
                continue
            try:
                if row == "agent":
                    r = run_agent(q.paper_id, q.question)
                    ans, ev = r["answer"], [p["text"] for p in r["evidence"]]
                else:
                    passages = evidence(row, q.paper_id, q.question)
                    out = answer(q.question, passages, None)
                    declined = out["answer"].strip().lower().rstrip(".") == "unanswerable"
                    ans = "Unanswerable" if declined else out["answer"]
                    ev = [] if declined else [p["text"] for p in passages if p["para_id"] in out["cited_ids"]]
            except Exception as e:
                print("FAILED", row, q.question_id, repr(e)[:200])
                continue
            f.write(json.dumps({"question_id": q.question_id, "predicted_answer": ans,
                                "predicted_evidence": ev}) + "\n")
            f.flush()


def main(argv=None) -> pd.DataFrame:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--mini", action="store_true", help="dev_mini (300 questions) instead of the full split")
    ap.add_argument("--rows", nargs="+", default=ROWS, choices=ROWS)
    a = ap.parse_args(argv)
    if a.mini:
        qs = pd.read_json("data/processed/questions_dev_mini.jsonl", lines=True, dtype=False)
    else:
        qs = load_tables(a.split)[1]
    name = f"{a.split}{'_mini' if a.mini else ''}"
    os.makedirs("results", exist_ok=True)
    table = []
    for row in a.rows:
        path = f"results/ablation_{name}_{row.replace('+', '_')}.jsonl"
        run_row(row, qs, path)
        with open(path, encoding="utf-8") as f:
            ids = [json.loads(x)["question_id"] for x in f if x.strip()]
        if len(ids) != len(set(ids)) or set(ids) != set(qs.question_id):
            raise RuntimeError(f"Incomplete or duplicate predictions: {row}. Resume before scoring.")
        table.append({"row": row, **score(path, GOLD.format(split=a.split), only_predicted=a.mini)})
    df = pd.DataFrame(table)
    df.to_csv(f"results/ablation_{name}{'_partial' if set(a.rows) != set(ROWS) else ''}.csv", index=False)
    print(df[["row", "Answer F1", "Evidence F1", "abstention_f1", "n_questions"]].to_string(index=False))
    return df


if __name__ == "__main__":
    main()
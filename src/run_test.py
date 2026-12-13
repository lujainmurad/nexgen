"""MW10: run the frozen system over a split ONCE, safely. Rerun the same command to resume.
    python src/run_test.py --split test --mode agent      # full agent
    python src/run_test.py --split test --mode no_agent   # plain RAG: retrieve, rerank, answer"""
from __future__ import annotations

import argparse
import json
import os
import time

import pandas as pd
from tqdm import tqdm

import config
from agent import load_modules, run_agent, simple_answer
from data import load_tables


def plain_modules() -> dict:
    m = load_modules(config.USE_STUBS)
    if "answer" in config.USE_STUBS:                  # same rule as the agent: real answers, plain prompt
        from llm import LLM
        m["answer"] = simple_answer(LLM(config.LLM_PROVIDER, config.LLM_MODEL).json)
    return m


def plain_rag(paper_id: str, question: str, m: dict) -> dict:
    """The "no agent" row: same modules, no judge and no rewrite; only the writer can decline."""
    evidence = m["rerank"](question, m["retrieve"](paper_id, question), config.TOP_N)
    out = m["answer"](question, evidence, None)
    if out["answer"].strip().lower().rstrip(".") == "unanswerable":
        return {"answer": "Unanswerable", "evidence": [], "abstained": True, "question_type": "",
                "trace": ["retrieve", "rerank", "generate: declined"]}
    cited = [p for p in evidence if p["para_id"] in out["cited_ids"]] or evidence[:1]
    return {"answer": out["answer"], "evidence": cited, "abstained": False, "question_type": "",
            "trace": ["retrieve", "rerank", "generate"]}


def main(argv=None) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--mode", choices=["agent", "no_agent"], default="agent")
    ap.add_argument("--questions", default=None, help="a questions .jsonl instead of the whole split (dev_mini)")
    ap.add_argument("--tag", default="", help="added to the output name, e.g. mini_v1")
    ap.add_argument("--limit", type=int, default=None, help="first N questions only (for a dry run)")
    ap.add_argument("--sleep", type=float, default=0.0, help="pause between questions, for rate limits")
    args = ap.parse_args(argv)

    qs = pd.read_json(args.questions, lines=True, dtype=False) if args.questions else load_tables(args.split)[1]
    if args.limit:
        qs = qs.head(args.limit)
    os.makedirs("results", exist_ok=True)
    path = f"results/{args.split}_{args.tag + '_' if args.tag else ''}{args.mode}.jsonl"
    done = set()
    if os.path.exists(path):
        done = {json.loads(line)["question_id"] for line in open(path, encoding="utf-8") if line.strip()}
    m = plain_modules() if args.mode == "no_agent" else None
    with open(path, "a", encoding="utf-8") as f:
        for q in tqdm(qs.itertuples(), total=len(qs), desc=f"{args.split} {args.mode}"):
            if q.question_id in done:
                continue
            t0 = time.time()
            try:
                r = run_agent(q.paper_id, q.question) if m is None else plain_rag(q.paper_id, q.question, m)
            except Exception as e:                     # log and move on; rerun later to retry these
                print("FAILED", q.question_id, repr(e)[:200])
                continue
            f.write(json.dumps({"question_id": q.question_id, "predicted_answer": r["answer"],
                                "predicted_evidence": [p["text"] for p in r["evidence"]],
                                "abstained": r["abstained"], "question_type": r["question_type"],
                                "trace": r["trace"], "seconds": round(time.time() - t0, 2)}) + "\n")
            f.flush()
            time.sleep(args.sleep)
    n = sum(1 for _ in open(path, encoding="utf-8"))
    print(f"{path}: {n} of {len(qs)} questions done")
    return path


if __name__ == "__main__":
    main()

"""MW10: run the frozen system over a split ONCE, safely.
Writes one JSON line per question as soon as it is answered, so a crash, a timeout or a
rate limit never loses work: rerun the same command and it skips the questions already done.

    python src/run_test.py --split test --mode agent      # full agent
    python src/run_test.py --split test --mode no_agent   # plain RAG: retrieve, rerank, answer
    python src/run_test.py --split dev --mode agent --workers 12   # 12 questions at a time (paid Gemini tier)
"""
from __future__ import annotations

import argparse
import json
import importlib
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

import config
from agent import get_agent, load_modules, run_agent, simple_answer
from data import load_tables


_LOCKED = False


def lock_models() -> None:
    """With several workers, the threads share the CPU models (retriever, reranker, verifier), whose
    tokenizers are not thread-safe; a lock lets one thread use them at a time. The LLM calls, which are
    most of the waiting, still run side by side. Call it before the agent or the modules are loaded."""
    global _LOCKED
    if _LOCKED:                                        # once per process, however often main() runs
        return
    _LOCKED = True
    lock = importlib.import_module("retrieval").LOCK
    for mod, fn in [("retrieval", "retrieve"), ("rerank", "rerank"), ("verify", "verify")]:
        module = importlib.import_module(mod)
        def locked(*a, _f=getattr(module, fn), **k):
            with lock:
                return _f(*a, **k)
        setattr(module, fn, locked)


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
    ap.add_argument("--sleep", type=float, default=0.0, help="pause after each question, for rate limits")
    ap.add_argument("--workers", type=int, default=1, help="questions answered at the same time")
    args = ap.parse_args(argv)

    qs = pd.read_json(args.questions, lines=True, dtype=False) if args.questions else load_tables(args.split)[1]
    if args.limit:
        qs = qs.head(args.limit)
    os.makedirs("results", exist_ok=True)
    path = f"results/{args.split}_{args.tag + '_' if args.tag else ''}{args.mode}.jsonl"
    done = set()
    if os.path.exists(path):
        done = {json.loads(line)["question_id"] for line in open(path, encoding="utf-8") if line.strip()}
    todo = [q for q in qs.itertuples() if q.question_id not in done]
    if args.workers > 1:
        lock_models()
    m = plain_modules() if args.mode == "no_agent" else None
    if m is None:
        get_agent()                                    # load the models once, before the threads start

    def one(q):
        t0 = time.time()
        r = run_agent(q.paper_id, q.question) if m is None else plain_rag(q.paper_id, q.question, m)
        time.sleep(args.sleep)
        return r, round(time.time() - t0, 2)

    with open(path, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(one, q): q for q in todo}
        for job in tqdm(as_completed(jobs), total=len(jobs), desc=f"{args.split} {args.mode}"):
            q = jobs[job]
            try:
                r, seconds = job.result()
            except Exception as e:                     # log and move on; rerun later to retry these
                print("FAILED", q.question_id, repr(e)[:200])
                continue
            f.write(json.dumps({"question_id": q.question_id, "predicted_answer": r["answer"],
                                "predicted_evidence": [p["text"] for p in r["evidence"]],
                                "abstained": r["abstained"], "question_type": r["question_type"],
                                "trace": r["trace"], "seconds": seconds}) + "\n")
            f.flush()                                  # only this thread writes, so lines never mix
    n = sum(1 for _ in open(path, encoding="utf-8"))
    print(f"{path}: {n} of {len(qs)} questions done")
    return path


if __name__ == "__main__":
    main()

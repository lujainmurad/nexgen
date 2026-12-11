"""GA4/LH7 model comparison over one frozen set of retrieved QASPER passages."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import generate
from qasper_evaluator import evaluate, get_answers_and_evidence

EVIDENCE = "results/dev_mini_evidence.jsonl"
QUESTIONS = "data/processed/questions_dev_mini.jsonl"
GOLD = "data/raw/qasper-dev-v0.3.json"


def read_rows(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_rows(path, rows):
    """Publish a complete JSONL file only after all rows have been produced."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=target.parent, delete=False
    )
    temporary = Path(output.name)
    try:
        with output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def fix_evidence(qs, retrieve, rerank, top_n: int = 5, path: str = EVIDENCE) -> None:
    """Run retrieval and reranking once for each question."""
    def evidence_rows():
        for q in qs.itertuples(index=False):
            yield {
                "question_id": q.question_id,
                "question": q.question,
                "passages": rerank(q.question, retrieve(q.paper_id, q.question), top_n),
            }

    write_rows(path, evidence_rows())


def run_model(client, out_path: str, evidence_path: str = EVIDENCE) -> dict:
    """Run the shared answer prompt with a client implementing json(prompt)."""
    rows = read_rows(evidence_path)
    ids = {row["question_id"] for row in rows}
    if not rows or len(ids) != len(rows):
        raise ValueError("Frozen evidence must contain unique question IDs and at least one row.")

    def predictions():
        for row in rows:
            passages = row["passages"]
            result = generate.answer(row["question"], passages, client=client)
            yield {
                "question_id": row["question_id"],
                "predicted_answer": result["answer"],
                "predicted_evidence": [
                    p["text"] for p in passages if p["para_id"] in result["cited_ids"]
                ],
            }

    started = perf_counter()
    write_rows(out_path, predictions())
    return {"answers": len(rows), "seconds_per_answer": round((perf_counter() - started) / len(rows), 2)}


def score_predictions(predictions_path, evidence_path, gold_path):
    """Score exactly the frozen questions using the official QASPER scorer."""
    ids = [row["question_id"] for row in read_rows(evidence_path)]
    with Path(gold_path).open(encoding="utf-8") as source:
        gold = get_answers_and_evidence(json.load(source), text_evidence_only=False)
    predictions = {
        row["question_id"]: {"answer": row["predicted_answer"], "evidence": row["predicted_evidence"]}
        for row in read_rows(predictions_path)
    }
    return evaluate({qid: gold[qid] for qid in ids}, predictions)


async def score_faithfulness(faithfulness, predictions_path, evidence_path=EVIDENCE):
    """Evaluate answered rows against the cited evidence with the shared RT7 judge."""
    questions = {row["question_id"]: row["question"] for row in read_rows(evidence_path)}
    rows = [
        {
            "question_id": row["question_id"],
            "question": questions[row["question_id"]],
            "answer": row["predicted_answer"],
            "contexts": row["predicted_evidence"],
        }
        for row in read_rows(predictions_path)
        if row["predicted_answer"] != "Unanswerable" and row["predicted_evidence"]
    ]
    scores = await faithfulness(rows) if rows else []
    successful = [score for score in scores if score is not None]
    return {
        "faithfulness": sum(successful) / len(successful) if successful else None,
        "faithfulness_scored": len(successful),
        "faithfulness_failures": len(rows) - len(successful),
    }


def main():
    import config

    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    freeze = subcommands.add_parser("freeze")
    freeze.add_argument("--questions", default=QUESTIONS)
    freeze.add_argument("--evidence", default=EVIDENCE)
    run = subcommands.add_parser("run")
    run.add_argument("--provider", default=config.LLM_PROVIDER)
    run.add_argument("--model", default=config.LLM_MODEL)
    run.add_argument("--evidence", default=EVIDENCE)
    run.add_argument("--gold", default=GOLD)
    run.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.command == "freeze":
        import pandas as pd

        from rerank import rerank
        from retrieval import retrieve

        rows = read_rows(args.questions)
        if not rows or len({row["question_id"] for row in rows}) != len(rows):
            parser.error("Questions must have unique IDs and include at least one row.")
        fix_evidence(pd.DataFrame(rows), retrieve, rerank, config.TOP_N, args.evidence)
        print(f"Saved evidence for {len(rows)} questions in {args.evidence}")
    else:
        from llm import LLM, PROVIDERS

        if args.provider not in PROVIDERS:
            parser.error(f"Choose a provider from {', '.join(PROVIDERS)}.")
        _, key = PROVIDERS[args.provider]
        if key and not os.environ.get(key):
            parser.error(f"Set {key} before running this provider.")
        client = LLM(args.provider, args.model, max_tokens=200)
        timing = run_model(client, args.out, args.evidence)
        usage = client.usage()
        scores = score_predictions(args.out, args.evidence, args.gold)
        report = {"provider": args.provider, "model": args.model, **timing, "usage": usage, **scores}
        rendered = json.dumps(report, indent=2)
        Path(args.out).with_suffix(".metrics.json").write_text(rendered + "\n", encoding="utf-8")
        print(rendered)


if __name__ == "__main__":
    main()

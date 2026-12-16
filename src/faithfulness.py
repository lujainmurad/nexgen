import argparse
import asyncio
import csv
import json
import math
import os
from pathlib import Path

from config import LLM_MODEL


def load_rows(predictions, evidence):
    def read(path):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)

    questions = {
        row["question_id"]: row["question"]
        for row in read(evidence)
    }

    for row in read(predictions):
        key = row["question_id"]

        yield {
            "question_id": key,
            "question": questions[key],
            "answer": row["predicted_answer"],
            "contexts": row["predicted_evidence"]
        }


def make_metric(model):
    from langchain_openai import ChatOpenAI
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness
    from ragas.run_config import RunConfig

    client = ChatOpenAI(
        model=model,
        api_key=os.environ["GEMINI_API_KEY"],
        base_url=(
            "https://generativelanguage.googleapis.com/"
            "v1beta/openai/"
        ),
        temperature=0,
        timeout=90,
        max_retries=1
    )

    llm = LangchainLLMWrapper(
        client,
        run_config=RunConfig(max_retries=2)
    )

    return Faithfulness(llm=llm)


async def evaluate_one(metric, row, callbacks):
    answer = row["answer"].strip()

    if answer.casefold().rstrip(".") in ("", "unanswerable"):
        return None, "abstained"

    contexts = [
        text for text in row["contexts"]
        if text.strip()
    ]

    if not contexts:
        return None, "no_citations"

    if metric is None:
        return None, "pending"

    from ragas import SingleTurnSample

    sample = SingleTurnSample(
        user_input=row["question"],
        response=answer,
        retrieved_contexts=contexts
    )

    try:
        score = await metric.single_turn_ascore(
            sample,
            callbacks=callbacks
        )

        score = float(score)

        if math.isfinite(score) and 0 <= score <= 1:
            return score, "scored"

        return None, "undefined"

    except Exception as exc:
        return None, type(exc).__name__


async def faithfulness(rows):
    metric = make_metric(LLM_MODEL)
    scores = []

    for row in rows:
        score, _ = await evaluate_one(metric, row, [])
        scores.append(score)

    return scores


async def run(args):
    rows = list(
        load_rows(args.predictions, args.evidence)
    )[:args.limit]

    if not args.check:
        from langchain_core.callbacks import (
            UsageMetadataCallbackHandler
        )

        metric = make_metric(args.model)

    args.output.mkdir(parents=True, exist_ok=True)

    scores = []
    statuses = {}
    usage = {}

    output_file = args.output / "scores.csv"

    with output_file.open(
        "w", newline="", encoding="utf-8"
    ) as stream:

        writer = csv.writer(stream)

        writer.writerow([
            "question_id",
            "faithfulness",
            "status"
        ])

        for i, row in enumerate(rows, 1):
            if args.check:
                score, status = await evaluate_one(
                    None, row, []
                )
            else:
                callback = UsageMetadataCallbackHandler()

                score, status = await evaluate_one(
                    metric, row, [callback]
                )

                for counts in callback.usage_metadata.values():
                    for key in ("input_tokens", "output_tokens"):
                        usage[key] = (
                            usage.get(key, 0)
                            + counts.get(key, 0)
                        )

            writer.writerow([
                row["question_id"],
                score,
                status
            ])

            stream.flush()

            statuses[status] = statuses.get(status, 0) + 1

            if score is not None:
                scores.append(score)

            print(f"{i}/{len(rows)}: {status}")

    summary = {
        "model": args.model,
        "check_only": args.check,
        "rows": len(rows),
        "scored": len(scores),
        "mean": (
            sum(scores) / len(scores)
            if scores else None
        ),
        "reported_tokens": usage,
        "statuses": statuses,
        "cost_note": (
            "Offline check: no API calls, $0."
            if args.check else
            "Check Gemini billing for actual charges and retries."
        )
    }

    if (
        usage
        and args.input_rate is not None
        and args.output_rate is not None
    ):
        summary["estimated_usd"] = (
            usage["input_tokens"] * args.input_rate
            + usage["output_tokens"] * args.output_rate
        ) / 1_000_000

    report = json.dumps(summary, indent=2)

    (args.output / "summary.json").write_text(
        report + "\n",
        encoding="utf-8"
    )

    print(report)

    if not args.check and not scores:
        raise SystemExit(
            "No scores returned. Check model access and quota."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("results/ga1_dev_mini.jsonl")
    )

    parser.add_argument(
        "--evidence",
        type=Path,
        default=Path("results/ga1_dev_mini_evidence.jsonl")
    )

    parser.add_argument("--model", default=LLM_MODEL)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--input-rate", type=float)
    parser.add_argument("--output-rate", type=float)

    args = parser.parse_args()

    if not args.check and not os.getenv("GEMINI_API_KEY"):
        parser.error("Set GEMINI_API_KEY or use --check.")

    args.output = args.output or Path(
        "results/rt7_check" if args.check
        else "results/rt7"
    )

    asyncio.run(run(args))

"""GA1: evaluate answer generation with human-annotated QASPER dev evidence."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import generate


def examples(papers):
    """Use annotated evidence verbatim so the official scorer can match citations."""
    for paper in papers.values():
        for question in paper["qas"]:
            evidence = list(dict.fromkeys(
                text
                for annotation in question["answers"]
                if not annotation["answer"]["unanswerable"]
                for text in annotation["answer"]["evidence"]
                if text.strip()
            ))
            if evidence:
                yield question, [
                    {"para_id": f"oracle:{i}", "text": text}
                    for i, text in enumerate(evidence, 1)
                ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path, help="Path to qasper-dev-v0.3.json")
    parser.add_argument("--model", help="Gemini model ID")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/oracle_dev.jsonl"))
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    papers = json.loads(args.gold.read_text(encoding="utf-8"))
    eligible = list(examples(papers))
    sample = eligible[:args.limit]
    print(f"{len(eligible)} dev questions have annotated evidence. Selected {len(sample)}.")
    if args.dry_run:
        return
    if not sample:
        parser.error("no questions with annotated evidence")
    if not args.model or not os.environ.get("GEMINI_API_KEY"):
        parser.error("provide --model and set GEMINI_API_KEY in the environment")
    scorer = args.gold.with_name("qasper_evaluator.py")
    if not scorer.is_file():
        parser.error(f"official scorer not found: {scorer}")

    from llm import LLM

    client = LLM("gemini", args.model, max_tokens=512)
    predictions = []
    for question, passages in sample:
        result = generate.answer(question["question"], passages, client=client)
        predictions.append({
            "question_id": question["question_id"],
            "predicted_answer": result["answer"],
            "predicted_evidence": [
                passage["text"] for passage in passages
                if passage["para_id"] in result["cited_ids"]
            ],
        })

    selected_ids = {row["question_id"] for row in predictions}
    subset = {}
    for paper_id, paper in papers.items():
        questions = [q for q in paper["qas"] if q["question_id"] in selected_ids]
        if questions:
            subset[paper_id] = {**paper, "qas": questions}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row) + "\n" for row in predictions), encoding="utf-8")
    subset_path = args.output.with_suffix(".gold.json")
    subset_path.write_text(json.dumps(subset), encoding="utf-8")
    subprocess.run(
        [sys.executable, "-X", "utf8", str(scorer), "--gold", str(subset_path),
         "--predictions", str(args.output)],
        check=True,
    )


if __name__ == "__main__":
    main()

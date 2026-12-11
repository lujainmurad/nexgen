"""Run GA2 on saved GA1 predictions and inspect entailment thresholds."""

import argparse
import csv
import json
from pathlib import Path

from verify import DEFAULT_THRESHOLD, _load_model, claim, verify


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("questions", type=Path, help="GA1 evidence JSONL containing questions")
    parser.add_argument("--output", type=Path, default=Path("ga2_dev_scores.csv"))
    args = parser.parse_args()

    questions = {row["question_id"]: row["question"] for row in read_jsonl(args.questions)}
    rows = read_jsonl(args.predictions)
    eligible = [row for row in rows if row["predicted_evidence"]
                and row["predicted_answer"].strip().lower().rstrip(".") not in ("", "unanswerable")]
    if not eligible:
        parser.error("no answers with citations")

    smoke = {
        "supported": "The experiment used 120 samples.",
        "contradicted": "The experiment used exactly 40 samples.",
        "unrelated": "The device was calibrated on Friday.",
    }
    for label, evidence in smoke.items():
        result = verify("The experiment used 120 samples.", [{"text": evidence}])
        print(f"Smoke {label}: {result}", flush=True)

    model, entailment_index = _load_model()
    hypotheses = [claim(questions[row["question_id"]], row["predicted_answer"]) for row in eligible]
    groups = []
    pairs = []
    for index, row in enumerate(eligible):
        for source in (index, (index + len(eligible) // 2) % len(eligible)):
            passages = [text for text in eligible[source]["predicted_evidence"] if text.strip()]
            start = len(pairs)
            pairs.extend((text, hypotheses[index]) for text in passages)
            groups.append(slice(start, len(pairs)))

    scores = model.predict(pairs, batch_size=8, apply_softmax=True, show_progress_bar=True)
    maxima = [max((float(row[entailment_index]) for row in scores[group]), default=0.0)
              for group in groups]
    cited, shuffled = maxima[::2], maxima[1::2]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["question_id", "cited_score", "shuffled_score", "supported_at_default"])
        writer.writerows((row["question_id"], original, control, original >= DEFAULT_THRESHOLD)
                         for row, original, control in zip(eligible, cited, shuffled, strict=True))

    print(f"Scored {len(eligible)} cited answers from {len(rows)} predictions.")
    print("Threshold | Original citations passing | Shuffled citations passing")
    for threshold in (0.3, 0.4, DEFAULT_THRESHOLD, 0.6, 0.7, 0.8, 0.9):
        original = sum(score >= threshold for score in cited)
        control = sum(score >= threshold for score in shuffled)
        print(f"{threshold:.1f} | {original}/{len(cited)} | {control}/{len(shuffled)}")
    print("Shuffled citations are a control. Threshold accuracy requires human support labels.")


if __name__ == "__main__":
    main()

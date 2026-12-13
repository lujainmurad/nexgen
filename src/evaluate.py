"""MW1: one command scores any predictions file with the official QASPER metrics, plus abstention.

    python src/evaluate.py results/dev_agent.jsonl --split dev
    python src/evaluate.py results/dev_agent.jsonl --split dev --only_predicted   # partial runs
    python src/evaluate.py results/test_agent.jsonl --split test --text_evidence_only

Every call appends a line to results/log.csv, which the report and slides are built from."""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os

from qasper_evaluator import evaluate, get_answers_and_evidence

GOLD = "data/raw/qasper-{split}-v0.3.json"


def load_predictions(path: str) -> dict:
    preds = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            p = json.loads(line)
            preds[p["question_id"]] = {"answer": p["predicted_answer"], "evidence": p["predicted_evidence"]}
    return preds


def abstention_scores(pred: dict, gold: dict) -> dict:
    """Positive class = unanswerable by majority of annotators (the rule used in data.py).
    Precision: of the questions we declined, how many were truly unanswerable.
    Recall: of the truly unanswerable questions, how many we declined."""
    tp = fp = fn = 0
    for qid, refs in gold.items():
        if qid not in pred:
            continue
        truth = sum(r["type"] == "none" for r in refs) > len(refs) / 2
        said = pred[qid]["answer"].strip().lower().rstrip(".") == "unanswerable"
        tp, fp, fn = tp + (said and truth), fp + (said and not truth), fn + (truth and not said)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"abstention_precision": round(p, 4), "abstention_recall": round(r, 4),
            "abstention_f1": round(2 * p * r / (p + r), 4) if p + r else 0.0, "n_abstained": tp + fp}


def score(predictions_jsonl: str, gold_json: str, text_evidence_only: bool = False,
          only_predicted: bool = False) -> dict:
    gold = get_answers_and_evidence(json.load(open(gold_json, encoding="utf-8")), text_evidence_only)
    pred = load_predictions(predictions_jsonl)
    if only_predicted:                      # the official script counts a missing question as 0
        gold = {q: refs for q, refs in gold.items() if q in pred}
    out = evaluate(gold, pred)
    flat = {"Answer F1": round(out["Answer F1"] * 100, 2), "Evidence F1": round(out["Evidence F1"] * 100, 2),
            **{f"Answer F1 {k}": round(v * 100, 2) for k, v in out["Answer F1 by type"].items()},
            "Missing predictions": out["Missing predictions"], "n_questions": len(gold)}
    return {**flat, **abstention_scores(pred, gold)}


def log(path: str, split: str, result: dict, note: str = "") -> None:
    os.makedirs("results", exist_ok=True)
    row = {"time": datetime.datetime.now().isoformat(timespec="minutes"), "file": path, "split": split,
           "note": note, **result}
    new = not os.path.exists("results/log.csv")
    with open("results/log.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--text_evidence_only", action="store_true")
    ap.add_argument("--only_predicted", action="store_true")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    res = score(a.predictions, GOLD.format(split=a.split), a.text_evidence_only, a.only_predicted)
    log(a.predictions, a.split, res, a.note)
    print(json.dumps(res, indent=2))

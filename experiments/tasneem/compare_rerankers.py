
import json
import re
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sentence_transformers import CrossEncoder

CANDIDATES = ROOT / "results/dev_mini_top20.jsonl"
QUESTIONS = ROOT / "data/processed/questions_dev_mini.jsonl"
OUTPUT = ROOT / "results/reranker_comparison.json"

MODELS = {
    "MiniLM": "cross-encoder/ms-marco-MiniLM-L6-v2",
    "BGE": "BAAI/bge-reranker-base",
}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def normalize(text):
    return re.sub(r"\s+", " ", text.strip())


def load_gold():
    gold = {}
    for q in load_jsonl(QUESTIONS):
        gold[q["question_id"]] = {
            normalize(e)
            for ref in q["references"]
            for e in ref["evidence"]
        }
    return gold


def dcg(relevances, k=5):
    return sum(
        rel / math.log2(i + 2)
        for i, rel in enumerate(relevances[:k])
    )


def evaluate(model, rows, gold):
    rr_values = []
    ndcg_values = []
    end_to_end_recall = []
    conditional_recall = []

    for row in rows:
        evidence = gold[row["question_id"]]
        passages = row["passages"]

        scores = model.predict(
            [(row["question"], p["text"]) for p in passages],
            batch_size=32,
            show_progress_bar=False,
        )

        ranked = sorted(
            zip(passages, scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )

        relevant = [
            int(normalize(p["text"]) in evidence)
            for p, _ in ranked
        ]

        candidate_hits = sum(relevant)
        top5_hits = sum(relevant[:5])

        # MRR
        rr = next(
            (1 / i for i, rel in enumerate(relevant, 1) if rel),
            0.0
        )
        rr_values.append(rr)

        # NDCG@5
        ideal = sorted(relevant, reverse=True)
        ideal_dcg = dcg(ideal)
        ndcg_values.append(
            dcg(relevant) / ideal_dcg if ideal_dcg else 0.0
        )

        # Recall@5 over all gold evidence
        end_to_end_recall.append(
            top5_hits / len(evidence) if evidence else 0.0
        )

        # Recall@5 among evidence present in candidates
        conditional_recall.append(
            top5_hits / candidate_hits if candidate_hits else 0.0
        )

    return {
        "MRR": sum(rr_values) / len(rows),
        "NDCG@5": sum(ndcg_values) / len(rows),
        "End_to_end_Recall@5": sum(end_to_end_recall) / len(rows),
        "Conditional_Recall@5": sum(conditional_recall) / len(rows),
    }


def main():
    rows = load_jsonl(CANDIDATES)
    gold = load_gold()

    print("Questions:", len(rows))
    print("Candidates:", sum(len(r["passages"]) for r in rows))

    results = {}

    for name, model_id in MODELS.items():
        print(f"\nLoading {name}: {model_id}")
        model = CrossEncoder(model_id, max_length=512)

        print(f"Evaluating {name}...")
        results[name] = evaluate(model, rows, gold)
        print(results[name])

        del model

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\nSaved comparison to:", OUTPUT)


if __name__ == "__main__":
    main()


import json
from pathlib import Path

from src.data import load_tables
from src.eval_retrieval import gold_sets, retrieval_metrics

project_root = Path(__file__).resolve().parents[2]

print("Loading development data...")
paragraphs, questions = load_tables("dev")

print("Loading hybrid retrieval results...")
results_file = project_root / "results" / "hybrid_top20_dev.json"

with open(results_file, "r", encoding="utf-8") as f:
    rankings = json.load(f)

print("Preparing gold evidence...")
gold, match_info = gold_sets(questions, paragraphs)

print("Evaluating hybrid retrieval...")
metrics = retrieval_metrics(rankings, gold)

print("\n========== HYBRID BASELINE RESULTS ==========")
print("Evidence matching:", match_info)

for metric, value in metrics.items():
    print(f"{metric}: {value}")

output_file = project_root / "results" / "tasneem_hybrid_baseline.json"

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(
        {"metrics": metrics, "evidence_matching": match_info},
        f,
        indent=4
    )

print("\nResults saved to:", output_file)

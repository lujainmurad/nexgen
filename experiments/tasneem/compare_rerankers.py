
import json
from pathlib import Path
import pandas as pd

project_root = Path(__file__).resolve().parents[2]
results_folder = project_root / "results"

files = {
    "Hybrid Baseline": "tasneem_hybrid_baseline.json",
    "MiniLM": "tasneem_minilm_metrics.json",
    "BGE": "tasneem_bge_metrics.json",
}

rows = []

for model_name, filename in files.items():
    with open(results_folder / filename, "r", encoding="utf-8") as f:
        data = json.load(f)

    metrics = data.get("metrics", data)

    rows.append({
        "Model": model_name,
        "Recall@1": metrics["R@1"],
        "Recall@3": metrics["R@3"],
        "Recall@5": metrics["R@5"],
        "Recall@10": metrics["R@10"],
        "Recall@20": metrics["R@20"],
        "MRR": metrics["MRR"],
    })

comparison = pd.DataFrame(rows).set_index("Model")

print("\n========== FINAL RERANKER COMPARISON ==========")
print(comparison.round(4).to_string())

output_file = results_folder / "tasneem_final_comparison.csv"
comparison.to_csv(output_file)

print("\nComparison saved to:", output_file)

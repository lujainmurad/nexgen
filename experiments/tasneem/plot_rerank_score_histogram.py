
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "results" / "dev_mini_evidence.jsonl"
OUTPUT = ROOT / "figures" / "rerank_score_histogram_dev_mini.png"

scores = []

with INPUT.open("r", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        for passage in record.get("passages", []):
            score = passage.get("rerank_score")
            if score is not None:
                scores.append(float(score))

if not scores:
    raise ValueError("No reranking scores found!")

print("Number of scores:", len(scores))
print("Mean:", np.mean(scores))
print("Median:", np.median(scores))
print("Standard deviation:", np.std(scores))
print("Minimum:", np.min(scores))
print("Maximum:", np.max(scores))

plt.figure(figsize=(9, 5))
plt.hist(scores, bins=30, edgecolor="black")
plt.xlabel("Cross-Encoder Reranking Score")
plt.ylabel("Number of Passages")
plt.title("Distribution of Reranking Scores - Dev Mini")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT, dpi=300)
plt.show()

print("Saved to:", OUTPUT)

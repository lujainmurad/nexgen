
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
results_folder = project_root / "results"

# Load comparison results
df = pd.read_csv(
    results_folder / "tasneem_final_comparison.csv"
)

# Plot Recall@K
recall_columns = [
    "Recall@1",
    "Recall@3",
    "Recall@5",
    "Recall@10",
    "Recall@20"
]

ax = df.set_index("Model")[recall_columns].T.plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_title("Retrieval Performance: Recall@K")
ax.set_xlabel("Metric")
ax.set_ylabel("Recall")
ax.set_ylim(0, 1)
ax.legend(title="Model")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    results_folder / "tasneem_recall_comparison.png",
    dpi=300
)
plt.show()

# Plot MRR
ax = df.set_index("Model")["MRR"].plot(
    kind="bar",
    figsize=(8, 5)
)

ax.set_title("Mean Reciprocal Rank Comparison")
ax.set_xlabel("Model")
ax.set_ylabel("MRR")
ax.set_ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    results_folder / "tasneem_mrr_comparison.png",
    dpi=300
)
plt.show()

print("Graphs saved successfully!")
print("Saved in:", results_folder)

# Score v2.1 on dev from the answers already saved (no Gemini calls, free).
#   %run -i "/content/drive/MyDrive/Colab Notebooks/gpu_v21_score.py"
import pandas as pd
from evaluate import score
v2 = pd.read_json("results/dev_v2_agent.jsonl", lines=True, dtype=False)
last = set(pd.read_json("results/dev_last_round.jsonl", lines=True, dtype=False).question_id)
new = pd.read_json("results/dev_v21_last_agent.jsonl", lines=True, dtype=False)
gap = last - set(new.question_id)
print(f"{len(last)} dev questions reached v2's last round; {len(new)} were asked again with v2.1. "
      f"{len(gap)} could not be (Gemini billing error) and keep their v2 answer.")
merged = pd.concat([v2[~v2.question_id.isin(set(new.question_id))], new], ignore_index=True)
merged.to_json("results/dev_v21_agent.jsonl", orient="records", lines=True)
KEEP = ["Answer F1", "Evidence F1", "Answer F1 extractive", "Answer F1 abstractive", "Answer F1 boolean",
        "Answer F1 none", "abstention_precision", "abstention_recall", "n_abstained"]
GOLD = "data/raw/qasper-dev-v0.3.json"
runs = {"frozen v1": "results/dev_v1_agent.jsonl", "v1 + rescue": "results/dev_v1_rescue_agent.jsonl",
        "v2 (one reader)": "results/dev_v2_agent.jsonl", "v2.1 (last round must answer)": "results/dev_v21_agent.jsonl"}
dev = pd.DataFrame({k: score(v, GOLD) for k, v in runs.items()}).T[KEEP]
display(dev)
# The rule fixed before looking: v2.1 replaces v2 if its dev Answer F1 is no more than 0.5 lower
# and its abstention precision is higher.
a, b = dev.loc["v2 (one reader)"], dev.loc["v2.1 (last round must answer)"]
print("v2.1 replaces v2:", bool(b["Answer F1"] >= a["Answer F1"] - 0.5 and b["abstention_precision"] > a["abstention_precision"]))
# How the 226 last-round questions changed
old = v2[v2.question_id.isin(last)].set_index("question_id").abstained.astype(bool)
nw = new.set_index("question_id").abstained.astype(bool)
both = pd.concat([old.rename("v2"), nw.rename("v2.1")], axis=1).dropna()
print(f"last-round questions: v2 refused {int(both.v2.sum())}, v2.1 refused {int(both['v2.1'].sum())}")
dev.to_csv("results/v21_dev.csv"); to_drive("results/v21_dev.csv", "results/dev_v21_agent.jsonl")

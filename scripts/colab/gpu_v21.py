# v2.1 (the last round must answer or say Unanswerable), then the held-out test set once.
#   %run -i "/content/drive/MyDrive/Colab Notebooks/gpu_v21.py"
import importlib, shutil, subprocess, time
import pandas as pd
subprocess.run("git fetch -q origin v2-full-system && git checkout -q -f FETCH_HEAD && git log -1 --format='code: v2-full-system at %h'", shell=True, check=True)
import config, llm, agent, run_test
importlib.reload(config); importlib.reload(llm); agent = importlib.reload(agent)
run_test.get_agent, run_test.run_agent = agent.get_agent, agent.run_agent
from evaluate import score
from data import load_tables
KEEP = ["Answer F1", "Evidence F1", "Answer F1 extractive", "Answer F1 abstractive", "Answer F1 boolean",
        "Answer F1 none", "abstention_precision", "abstention_recall", "n_abstained"]
config.AGENT_VERSION = 2; agent._AGENT = None

# 1. dev. The change only acts on questions that reach the last round, so only those are asked again:
#    the questions v2 settled in rounds 1 and 2 meet exactly the same prompts as before and keep their answers.
v2 = pd.read_json("results/dev_v2_agent.jsonl", lines=True, dtype=False)
last = v2[v2.trace.apply(lambda t: t.count("rewrite") >= 2)].question_id
qs = load_tables("dev")[1]
qs[qs.question_id.isin(last)].to_json("results/dev_last_round.jsonl", orient="records", lines=True)
print(f"{len(last)} of {len(v2)} dev questions reached v2's last round; asking them again")
args = ["--split", "dev", "--questions", "results/dev_last_round.jsonl", "--tag", "v21_last", "--workers", "12"]
path = run_test.main(args); path = run_test.main(args)
new = pd.read_json(path, lines=True, dtype=False)
merged = pd.concat([v2[~v2.question_id.isin(last)], new], ignore_index=True)
merged.to_json("results/dev_v21_agent.jsonl", orient="records", lines=True)
GOLD = "data/raw/qasper-dev-v0.3.json"
dev = pd.DataFrame({"frozen v1": score("results/dev_v1_agent.jsonl", GOLD), "v2": score("results/dev_v2_agent.jsonl", GOLD),
                    "v2.1 (last round must answer or abstain)": score("results/dev_v21_agent.jsonl", GOLD)}).T[KEEP]
display(dev)
dev.to_csv("results/v21_dev.csv"); to_drive("results/v21_dev.csv", "results/dev_v21_agent.jsonl")

# 2. The rule fixed before looking: v2.1 replaces v2 if its dev Answer F1 is no more than 0.5 lower and its
#    abstention precision is higher. The chosen version then runs ONCE on the 1,451 test questions.
better = dev.iloc[2]["Answer F1"] >= dev.iloc[1]["Answer F1"] - 0.5 and dev.iloc[2]["abstention_precision"] > dev.iloc[1]["abstention_precision"]
CHOSEN = "v21" if better else "v2"
print("chosen for test:", CHOSEN)
if CHOSEN == "v2":                                    # v2 without the last-round prompt
    agent.FINAL_READ_PROMPT = agent.READ_PROMPT
agent._AGENT = None
t0 = time.time()
args = ["--split", "test", "--tag", CHOSEN, "--workers", "12"]
path = run_test.main(args); path = run_test.main(args)
GOLD_T = "data/raw/qasper-test-v0.3.json"
test = pd.DataFrame({"plain RAG (v1 baseline)": score("results/test_v1_no_agent.jsonl", GOLD_T),
                     "frozen v1 agent": score("results/test_v1_agent.jsonl", GOLD_T),
                     f"{CHOSEN} agent": score(path, GOLD_T)}).T[KEEP + ["Missing predictions", "n_questions"]]
display(test)
print(f"test run: {(time.time() - t0) / 60:.1f} min")
test.to_csv("results/final_scores_v2.csv"); to_drive("results/final_scores_v2.csv", path)

# v2.2 = v2.1 + read the whole paper once before abstaining. Dev first (only the questions v2.1 refused change),
# then the version the dev rule picks runs ONCE on the 1,451 test questions. About $1 of Gemini in all.
#   %run -i "/content/drive/MyDrive/Colab Notebooks/gpu_v22.py"
import importlib, subprocess, time
import pandas as pd
subprocess.run("git fetch -q origin v2-full-system && git checkout -q -f FETCH_HEAD && git log -1 --format='code: v2-full-system at %h'", shell=True, check=True)
import config, llm, retrieval, agent, run_test
importlib.reload(config); importlib.reload(llm); agent = importlib.reload(agent)
if not hasattr(retrieval, "paper_paragraphs"):          # this kernel imported retrieval before the new function;
    src = open("src/retrieval.py").read()                # reloading it would drop the thread lock and the index
    exec(src[src.index("def paper_paragraphs"):src.index("\ndef retrieve(")], retrieval.__dict__)
run_test.get_agent, run_test.run_agent = agent.get_agent, agent.run_agent
from evaluate import score
from data import load_tables
KEEP = ["Answer F1", "Evidence F1", "Answer F1 extractive", "Answer F1 abstractive", "Answer F1 boolean",
        "Answer F1 none", "abstention_precision", "abstention_recall", "n_abstained"]
config.AGENT_VERSION, config.READ_PAPER = 2, True

def run(split, tag, questions=None):
    agent._AGENT = None
    args = ["--split", split, "--tag", tag, "--workers", "12"] + (["--questions", questions] if questions else [])
    run_test.main(args)
    return run_test.main(args)                          # the second call only retries questions that failed

# 1. dev: v2.2 changes only the questions v2.1 refused; the others meet the same prompts as before.
v21 = pd.read_json("results/dev_v21_agent.jsonl", lines=True, dtype=False)
refused = v21[v21.abstained.astype(bool)].question_id
qs = load_tables("dev")[1]
qs[qs.question_id.isin(refused)].to_json("results/dev_v21_refused.jsonl", orient="records", lines=True)
print(f"v2.1 refused {len(refused)} dev questions; asking them again with the whole-paper check")
new = pd.read_json(run("dev", "v22_refused", "results/dev_v21_refused.jsonl"), lines=True, dtype=False)
pd.concat([v21[~v21.question_id.isin(set(new.question_id))], new], ignore_index=True).to_json(
    "results/dev_v22_agent.jsonl", orient="records", lines=True)
GOLD = "data/raw/qasper-dev-v0.3.json"
runs = {"frozen v1": "results/dev_v1_agent.jsonl", "v2": "results/dev_v2_agent.jsonl",
        "v2.1 (last round must answer)": "results/dev_v21_agent.jsonl", "v2.2 (+ whole paper before refusing)": "results/dev_v22_agent.jsonl"}
dev = pd.DataFrame({k: score(v, GOLD) for k, v in runs.items()}).T[KEEP]
display(dev)
print("whole-paper check:", new.trace.apply(lambda t: any(x.startswith("read paper: answer") for x in t)).sum(),
      "answered,", new.abstained.astype(bool).sum(), "still refused")
dev.to_csv("results/v22_dev.csv"); to_drive("results/v22_dev.csv", "results/dev_v22_agent.jsonl")

# 2. The rule fixed before looking: v2.2 replaces v2.1 if its dev Answer F1 is no more than 0.5 lower and its
#    abstention precision is higher. The chosen version then runs ONCE on test.
a, b = dev.iloc[2], dev.iloc[3]
CHOSEN = "v22" if b["Answer F1"] >= a["Answer F1"] - 0.5 and b["abstention_precision"] > a["abstention_precision"] else "v21"
config.READ_PAPER = CHOSEN == "v22"
print("chosen for test:", CHOSEN)
t0 = time.time()
path = run("test", CHOSEN)
GOLD_T = "data/raw/qasper-test-v0.3.json"
test = pd.DataFrame({"plain RAG (baseline)": score("results/test_v1_no_agent.jsonl", GOLD_T),
                     "frozen v1 agent": score("results/test_v1_agent.jsonl", GOLD_T),
                     f"{CHOSEN} agent": score(path, GOLD_T)}).T[KEEP + ["Missing predictions", "n_questions"]]
display(test)
print(f"test run: {(time.time() - t0) / 60:.1f} min")
test.to_csv("results/final_scores_v2.csv"); to_drive("results/final_scores_v2.csv", path)

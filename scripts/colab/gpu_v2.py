# Agent v2 on the full dev set, and a study of the answer checker. In the GPU notebook's session:
#   %run -i "/content/drive/MyDrive/Colab Notebooks/gpu_v2.py"
import importlib, json, shutil, subprocess, time
import numpy as np, pandas as pd
subprocess.run("git fetch -q origin v2-full-system && git checkout -q -f FETCH_HEAD", shell=True, check=True)
import config, agent, run_test, retrieval
importlib.reload(config); agent = importlib.reload(agent)
run_test.get_agent, run_test.run_agent = agent.get_agent, agent.run_agent
retrieval._HYBRID = None
from evaluate import score
from data import load_tables
GOLD_DEV = "data/raw/qasper-dev-v0.3.json"
KEEP = ["Answer F1", "Evidence F1", "Answer F1 extractive", "Answer F1 abstractive", "Answer F1 boolean",
        "Answer F1 none", "abstention_precision", "abstention_recall", "n_abstained"]

# 1. v2 on all 1,005 dev questions
config.AGENT_VERSION = 2; agent._AGENT = None
t0 = time.time()
args = ["--split", "dev", "--tag", "v2", "--workers", "12"]
path = run_test.main(args); path = run_test.main(args)
rows = {"frozen v1": {k: score("results/dev_v1_agent.jsonl", GOLD_DEV).get(k) for k in KEEP},
        "v1 + rescue": {k: score("results/dev_v1_rescue_agent.jsonl", GOLD_DEV).get(k) for k in KEEP},
        "v2 (one reader)": {k: score(path, GOLD_DEV).get(k) for k in KEEP}}
cmp = pd.DataFrame(rows).T
display(cmp)
pred = pd.read_json(path, lines=True, dtype=False)
calls = pred.trace.apply(lambda t: sum(s.startswith(("read:", "judge: LLM", "rewrite", "generate", "rescue")) and s != "read: no paragraphs" for s in t))
print(f"v2: {(time.time() - t0) / 60:.1f} min | LLM calls per question {calls.mean():.2f} | seconds per question {pred.seconds.mean():.2f}")
cmp.to_csv("results/v2_vs_v1_dev.csv"); shutil.copy(path, OUT); to_drive("results/v2_vs_v1_dev.csv")
config.AGENT_VERSION = 1; agent._AGENT = None

# 2. The checker: which claim does the NLI model judge best? Answered dev questions of the v1 + rescue run,
#    "correct" = Answer F1 >= 0.5. AUC: how well the entailment score separates correct from wrong answers.
from qasper_evaluator import token_f1_score, normalize_answer
from sklearn.metrics import roc_auc_score
import verify
qs = load_tables("dev")[1].set_index("question_id")
runs = pd.read_json("results/dev_v1_rescue_agent.jsonl", lines=True, dtype=False)
runs = runs[~runs.abstained & runs.predicted_evidence.map(bool)]
runs["f1"] = [max(token_f1_score(r.predicted_answer, ref["answer"]) for ref in qs.loc[r.question_id, "references"]) for r in runs.itertuples()]
runs["question"] = [qs.loc[q, "question"] for q in runs.question_id]
model, ent = verify._load_model()
def nli(claims):
    out = []
    for c, ev in zip(claims, runs.predicted_evidence):
        p = model.predict([(t, c) for t in ev], apply_softmax=True, show_progress_bar=False, batch_size=32)
        out.append(float(max(row[ent] for row in p)))
    return np.array(out)
def lexical(r):
    words = set(normalize_answer(r.predicted_answer).split())
    text = set(normalize_answer(" ".join(r.predicted_evidence)).split())
    return len(words & text) / len(words) if words else 0.0
claims = {
    "now: question? answer.": [agent.claim(q, a) for q, a in zip(runs.question, runs.predicted_answer)],
    "answer alone": list(runs.predicted_answer),
    'The answer to "question" is answer.': [f'The answer to "{q}" is {a}.' for q, a in zip(runs.question, runs.predicted_answer)],
}
y = (runs.f1 >= 0.5).values
study = {}
for name, cl in claims.items():
    s = nli(cl)
    study[name] = {"AUC": round(roc_auc_score(y, s), 3), "supported at 0.5": round(float((s >= 0.5).mean()), 3),
                   "supported when correct": round(float((s[y] >= 0.5).mean()), 3), "supported when wrong": round(float((s[~y] >= 0.5).mean()), 3)}
lex = runs.apply(lexical, axis=1).values
for t in (0.6, 0.8, 1.0):
    study[f"answer words in the cited text >= {t}"] = {"AUC": round(roc_auc_score(y, lex), 3), "supported at 0.5": round(float((lex >= t).mean()), 3),
        "supported when correct": round(float((lex[y] >= t).mean()), 3), "supported when wrong": round(float((lex[~y] >= t).mean()), 3)}
study = pd.DataFrame(study).T
print(f"{len(runs)} answered dev questions, {y.mean():.0%} correct (F1 >= 0.5)")
display(study)
study.to_csv("results/checker_study_dev.csv"); to_drive("results/checker_study_dev.csv")

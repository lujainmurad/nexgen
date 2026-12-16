# Why does v2 still refuse answerable questions? Free (no Gemini): replays each refusal's searches from its trace.
#   %run -i "/content/drive/MyDrive/Colab Notebooks/gpu_refusal_diag.py"
import pandas as pd
from data import load_tables
from eval_retrieval import gold_sets
from retrieval import retrieve
from rerank import rerank
paras, qs = load_tables("dev")
gold, _ = gold_sets(qs, paras)
pred = pd.read_json("results/dev_v2_agent.jsonl", lines=True, dtype=False).merge(
    qs[["question_id", "paper_id", "question", "unanswerable"]], on="question_id")
refused = pred[pred.abstained.astype(bool) & ~pred.unanswerable.astype(bool)]
rows = []
for r in refused.itertuples():
    g = set().union(*gold.get(r.question_id, [set()]))
    if not g:                                              # answerable, but the gold evidence is a figure or table only
        rows.append({"question_id": r.question_id, "case": "gold evidence is not text (figure/table)"}); continue
    read, seen, top20 = [], set(), set()
    for q in [t[len("retrieve: "):] for t in r.trace if t.startswith("retrieve: ")]:
        cands = retrieve(r.paper_id, q)
        top20 |= {p["para_id"] for p in cands}
        new = rerank(r.question, [p for p in cands if p["para_id"] not in seen], 5)
        seen |= {p["para_id"] for p in new}; read += new
    case = ("gold paragraph WAS read: the reader missed it" if g & seen else
            "gold retrieved (top 20) but not reranked into the 5 read" if g & top20 else "gold never retrieved")
    rows.append({"question_id": r.question_id, "case": case, "question": r.question})
diag = pd.DataFrame(rows)
print(f"v2 refused {int(pred.abstained.sum())} dev questions; {len(refused)} of them have an answer. Why:")
display(diag.case.value_counts().to_frame("questions").assign(share=lambda d: (d.questions / d.questions.sum()).round(3)))
diag.to_csv("results/v2_refusal_causes_dev.csv", index=False); to_drive("results/v2_refusal_causes_dev.csv")
for c in diag.case.unique():
    ex = diag[diag.case == c].head(3)
    print(f"\n{c}:"); [print("  -", q) for q in ex.get("question", pd.Series(dtype=str)).dropna()]

"""RT5: where does the system do well, and where does it fail? Answer F1, Evidence F1 and refusals on the
test set by answer type and by where the gold evidence sits in the paper, for the final v2.2 agent next to
plain RAG (hybrid + reranker + one LLM call).

    python src/results_by_type.py        # CPU, seconds; reads the saved test predictions

Writes results/rt5_by_type.csv, results/rt5_by_location.csv and figures/errors_by_type_and_location.png."""
from __future__ import annotations

import json

import pandas as pd

from data import load_tables
from eval_retrieval import gold_sets
from evaluate import GOLD
from qasper_evaluator import get_answers_and_evidence, paragraph_f1_score, token_f1_score

SYSTEMS = {"v2.2 agent": "results/test_v22_agent.jsonl", "plain RAG": "results/test_v1_no_agent.jsonl"}


def per_question(path: str, split: str = "test") -> pd.DataFrame:
    """Every question's Answer F1 and Evidence F1 (best reference), exactly as qasper_evaluator scores them."""
    gold = get_answers_and_evidence(json.load(open(GOLD.format(split=split), encoding="utf-8")), False)
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            p = json.loads(line)
            refs = gold[p["question_id"]]
            rows.append({"question_id": p["question_id"],
                         "answer_f1": max(token_f1_score(p["predicted_answer"], r["answer"]) for r in refs),
                         "evidence_f1": max(paragraph_f1_score(p["predicted_evidence"], r["evidence"]) for r in refs),
                         "refused": p["predicted_answer"].strip().lower().rstrip(".") == "unanswerable"})
    return pd.DataFrame(rows)


def locations(split: str = "test") -> pd.DataFrame:
    """Where each question's gold evidence sits: a table or figure, or the first, middle or last third of the text."""
    paras, qs = load_tables(split)
    gold, _ = gold_sets(qs, paras)
    info = paras.drop_duplicates("para_id").set_index("para_id")
    n_text = paras[~paras.is_float].groupby("paper_id").idx.max() + 1

    def where(question_id: str, paper_id: str) -> str:
        ids = set().union(*gold.get(question_id, [set()]))
        if not ids:
            return "no evidence"
        if any(info.at[i, "is_float"] for i in ids):
            return "table or figure"
        rel = min(info.at[i, "idx"] for i in ids) / n_text[paper_id]
        return "first third" if rel < 1 / 3 else "middle third" if rel < 2 / 3 else "last third"

    return qs.assign(location=[where(q.question_id, q.paper_id) for q in qs.itertuples()])[
        ["question_id", "answer_type", "location"]]


def main() -> dict[str, pd.DataFrame]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    where = locations("test")
    out = {"answer_type": [], "location": []}
    for system, path in SYSTEMS.items():
        df = per_question(path).merge(where, on="question_id")
        print(f"{system}: Answer F1 {100 * df.answer_f1.mean():.2f}, Evidence F1 {100 * df.evidence_f1.mean():.2f}")
        for key in out:
            g = df.groupby(key).agg(questions=("question_id", "size"), answer_f1=("answer_f1", "mean"),
                                    evidence_f1=("evidence_f1", "mean"), refused=("refused", "mean"))
            g[["answer_f1", "evidence_f1", "refused"]] = (100 * g[["answer_f1", "evidence_f1", "refused"]]).round(1)
            out[key].append(g.reset_index().assign(system=system))
    tables = {k: pd.concat(v, ignore_index=True) for k, v in out.items()}
    tables["answer_type"].to_csv("results/rt5_by_type.csv", index=False)
    tables["location"].to_csv("results/rt5_by_location.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, (key, title) in zip(ax, [("answer_type", "Answer F1 by answer type"),
                                    ("location", "Answer F1 by where the evidence is")]):
        tables[key].pivot(index=key, columns="system", values="answer_f1").plot.bar(ax=a, rot=15, title=title)
        a.set_xlabel(""); a.set_ylabel("Answer F1 (test)")
    plt.tight_layout(); plt.savefig("figures/errors_by_type_and_location.png", dpi=150)
    for t in tables.values():
        print(t.to_string(index=False))
    return tables


if __name__ == "__main__":
    main()

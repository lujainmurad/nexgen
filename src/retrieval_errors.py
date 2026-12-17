"""TQ6: where retrieval loses the evidence on the test set. For each question with gold evidence, a gold
paragraph is either in the reranked top TOP_N that the LLM reads ("found in top 5"), among the RETRIEVE_K
hybrid candidates but reranked lower ("ranked too low"), or not among the candidates at all ("never
retrieved"). Split by answer type and evidence kind, with the final agent's Answer F1 and refusals per group.

    python src/retrieval_errors.py       # after src/test_retrieval_rows.py; CPU, seconds

Writes results/tq6_retrieval_errors.csv and results/tq6_examples.csv."""
from __future__ import annotations

import json

import pandas as pd

import config
from data import load_tables
from eval_retrieval import gold_sets
from results_by_type import per_question

CATEGORIES = ["found in top 5", "ranked too low", "never retrieved"]


def main() -> pd.DataFrame:
    paras, qs = load_tables("test")
    gold, _ = gold_sets(qs, paras)
    runs: dict[str, dict] = {}
    for line in open("results/test_retrieval_rankings.jsonl", encoding="utf-8"):
        r = json.loads(line)
        runs.setdefault(r["row"], {})[r["question_id"]] = r["top20"]
    is_float, text_of = dict(zip(paras.para_id, paras.is_float)), dict(zip(paras.para_id, paras.text))
    agent = per_question("results/test_v22_agent.jsonl").set_index("question_id")
    rows = []
    for q in qs[qs.question_id.isin(gold)].itertuples():
        union = set().union(*gold[q.question_id])
        reranked = runs["hybrid+rerank"][q.question_id]
        rank = next((i for i, p in enumerate(reranked, start=1) if p in union), None)
        category = CATEGORIES[0] if rank and rank <= config.TOP_N else CATEGORIES[1] if rank else CATEGORIES[2]
        first_gold = min(union, key=lambda p: (p not in reranked, reranked.index(p) if p in reranked else 0, p))
        rows.append({"question_id": q.question_id, "question": q.question, "answer_type": q.answer_type,
                     "evidence": "table or figure" if any(is_float.get(p, False) for p in union) else "text",
                     "category": category, "best reranked rank": rank, "gold paragraph": text_of[first_gold][:400],
                     "agent answer F1": round(100 * agent.at[q.question_id, "answer_f1"], 1),
                     "agent refused": bool(agent.at[q.question_id, "refused"])})
    df = pd.DataFrame(rows)
    summary = df.groupby("category").agg(questions=("question_id", "size"),
                                         agent_answer_f1=("agent answer F1", "mean"),
                                         agent_refused=("agent refused", "mean")).reindex(CATEGORIES)
    summary["share"] = (100 * summary.questions / len(df)).round(1)
    summary["agent_answer_f1"] = summary.agent_answer_f1.round(1)
    summary["agent_refused"] = (100 * summary.agent_refused).round(1)
    table = summary.join(pd.crosstab(df.category, df.evidence)).join(pd.crosstab(df.category, df.answer_type))
    table.reset_index().to_csv("results/tq6_retrieval_errors.csv", index=False)
    examples = pd.concat([df[df.category == c].sample(min(3, (df.category == c).sum()), random_state=42)
                          for c in CATEGORIES[1:]])
    examples.to_csv("results/tq6_examples.csv", index=False)
    print(table.to_string())
    return table


if __name__ == "__main__":
    main()

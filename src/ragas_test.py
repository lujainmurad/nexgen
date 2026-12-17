"""MW7: RAGAS faithfulness of the final agent's test answers, with Randa's RT7 metric (src/faithfulness.py:
RAGAS Faithfulness, Gemini as the judge through its OpenAI-compatible endpoint, the same judge as GA4).
As the build guide says: 300 answered test answers sampled with random_state=42; scored 8 at a time.

    pip install -r requirements-rt.txt && python src/ragas_test.py       # GEMINI_API_KEY in the environment

Writes results/ragas_test_300.csv and results/ragas_test_300_summary.json (tokens and estimated cost)."""
from __future__ import annotations

import asyncio
import json
import time

import pandas as pd

import config
import faithfulness as F
from data import load_tables

PRICE_IN, PRICE_OUT = 0.30, 2.50     # USD per million tokens for the judge (results/ga4_model_comparison.csv)


async def main(n: int = 300, concurrency: int = 8, path: str = "results/test_v22_agent.jsonl") -> dict:
    from langchain_core.callbacks import UsageMetadataCallbackHandler

    pred = pd.read_json(path, lines=True, dtype=False)
    _, qs = load_tables("test")
    info = qs.set_index("question_id")
    sample = pred[~pred.abstained].sample(n=n, random_state=42)
    rows = [{"question_id": r.question_id, "question": info.at[r.question_id, "question"],
             "answer": r.predicted_answer, "contexts": r.predicted_evidence} for r in sample.itertuples()]
    metric, usage, sem = F.make_metric(config.LLM_MODEL), UsageMetadataCallbackHandler(), asyncio.Semaphore(concurrency)

    async def one(row):
        async with sem:
            return await F.evaluate_one(metric, row, [usage])

    started = time.time()
    scores = await asyncio.gather(*[one(r) for r in rows])
    df = pd.DataFrame({"question_id": [r["question_id"] for r in rows],
                       "answer_type": [info.at[r["question_id"], "answer_type"] for r in rows],
                       "faithfulness": [s for s, _ in scores], "status": [st for _, st in scores]})
    df.to_csv("results/ragas_test_300.csv", index=False)
    tokens = {k: sum(v.get(k, 0) for v in usage.usage_metadata.values()) for k in ("input_tokens", "output_tokens")}
    summary = {"system": path, "judge": config.LLM_MODEL, "answers": len(rows),
               "scored": int(df.faithfulness.notna().sum()), "mean faithfulness": round(float(df.faithfulness.mean()), 4),
               "share fully faithful (1.0)": round(float((df.faithfulness == 1).mean()), 4),
               "by answer type": df.groupby("answer_type").faithfulness.mean().round(4).to_dict(),
               "statuses": df.status.value_counts().to_dict(), "minutes": round((time.time() - started) / 60, 1),
               **tokens, "estimated USD": round((tokens["input_tokens"] * PRICE_IN + tokens["output_tokens"] * PRICE_OUT) / 1e6, 3)}
    with open("results/ragas_test_300_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    asyncio.run(main())

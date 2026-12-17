"""MW11 (optional extension): mirror the experiment results into MLflow: one experiment per task, one run
per result row, its settings as parameters and its scores as metrics.

    pip install mlflow && python src/log_mlflow.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db       # then open http://127.0.0.1:5000

Reads the CSV files in results/ listed below (a missing file is skipped) and rebuilds mlflow.db from them
each time, so it always matches the results folder; mlflow.db itself is not committed."""
from __future__ import annotations

import os
import re

import pandas as pd

EXPERIMENTS = {   # experiment: results file (its first column names the run)
    "TQ1 BM25 tuning (dev)": "results/tq1_bm25_tuning.csv",
    "TQ1 fusion tuning (dev)": "results/tq1_fusion_tuning.csv",
    "TQ2 rerankers (dev)": "results/tq2_rerankers.csv",
    "AA1 embedding models (dev)": "results/aa1_embedding_comparison.csv",
    "AA2 dense fine-tuning (dev)": "results/aa2_dense_finetuning.csv",
    "LH13/TQ4 reranker fine-tuning (dev)": "results/tq4_reranker_dev.csv",
    "LH5 abstention rules (dev_mini)": "results/lh5_rules_dev_mini.csv",
    "LH5 abstention threshold sweep (dev)": "results/abstention_sweep_dev.csv",
    "LH8 give-up option (dev_mini)": "results/give_up_dev_mini.csv",
    "Agent versions (dev)": "results/v22_dev.csv",
    "Agent v2 vs plain RAG (dev_mini)": "results/agent_v2_vs_plain_rag_dev_mini.csv",
    "MW4 ablation (dev_mini)": "results/ablation_dev_mini.csv",
    "GA4/LH7/LH6 LLM comparison (dev_mini)": "results/ga4_model_comparison.csv",
    "LH6 QLoRA (dev_mini)": "results/lh6_qlora.csv",
    "RT8 NLI verification threshold (dev_mini)": "results/thresholds.csv",
    "RT2/RT3 question-type classifier (dev)": "results/rt2_rt3_classifier.csv",
    "MW1 evaluation log": "results/log.csv",
    "MW10/MW7 test results": "results/final_test_results.csv",
    "AA5/TQ5 retrieval rows (test)": "results/test_retrieval_rows.csv",
    "TQ6 retrieval errors (test)": "results/tq6_retrieval_errors.csv",
    "RT5 results by answer type (test)": "results/rt5_by_type.csv",
    "RT5 results by evidence location (test)": "results/rt5_by_location.csv",
}


def key(name: str) -> str:
    """MLflow names allow letters, digits, _ - . / and spaces."""
    return re.sub(r"[^\w\-./ ]", "_", str(name)).strip() or "value"


def main(db: str = "mlflow.db") -> pd.DataFrame:
    import mlflow

    if os.path.exists(db):
        os.remove(db)
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    for experiment, path in EXPERIMENTS.items():
        if not os.path.exists(path):
            print("skipped (not there yet):", path)
            continue
        mlflow.set_experiment(experiment)
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            with mlflow.start_run(run_name=key(row.iloc[0])[:250]):
                mlflow.set_tag("results_file", path)
                for col, val in row.items():
                    if pd.isna(val):
                        continue
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        mlflow.log_metric(key(col), float(val))
                    else:
                        mlflow.log_param(key(col)[:250], str(val)[:500])
        print(f"{experiment}: {len(df)} runs")
    runs = mlflow.search_runs(search_all_experiments=True)
    print(len(runs), "runs in", db)
    return runs


if __name__ == "__main__":
    main()

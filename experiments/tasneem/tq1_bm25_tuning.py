
from pathlib import Path
from itertools import product

import pandas as pd
from tqdm import tqdm

from src.data import load_tables
from src.retrieval import BM25Retriever, bm25_tokenizer
from src.eval_retrieval import gold_sets, retrieval_metrics


# ==========================================
# 1. LOAD QASPER DEVELOPMENT DATA
# ==========================================

print("Loading QASPER development data...")

paragraphs, questions = load_tables("dev")

print("Development paragraphs:", len(paragraphs))
print("Development questions:", len(questions))

gold, evidence_stats = gold_sets(questions, paragraphs)

print("Evidence matching:", evidence_stats)
print("Questions with usable gold evidence:", len(gold))


# ==========================================
# 2. DEFINE BM25 CONFIGURATIONS
# ==========================================

k1_values = [1.2, 1.5, 2.0]
b_values = [0.3, 0.5, 0.75, 1.0]
stemming_values = [False, True]

configurations = list(
    product(k1_values, b_values, stemming_values)
)

print("Total configurations:", len(configurations))


# ==========================================
# 3. RUN BM25 EXPERIMENTS
# ==========================================

all_results = []

for k1, b, stemming in configurations:

    print(
        f"\nTesting k1={k1}, b={b}, "
        f"stemming={stemming}"
    )

    # Use the team's actual BM25 implementation
    retriever = BM25Retriever(
        paragraphs,
        k1=k1,
        b=b,
        tokenizer=bm25_tokenizer(stemming)
    )

    rankings = {}

    for question in tqdm(
        questions.itertuples(),
        total=len(questions)
    ):

        paper_id = question.paper_id
        question_id = question.question_id

        if question_id not in gold:
            continue

        ranked_results = retriever.rank(
            paper_id,
            question.question
        )

        # The evaluator expects paragraph IDs, not (ID, score) tuples
        rankings[question_id] = [
            para_id for para_id, score in ranked_results
        ]

    # Evaluate using the team's evaluator
    metrics = retrieval_metrics(rankings, gold)

    result = {
        "k1": k1,
        "b": b,
        "stemming": stemming,
        **metrics
    }

    all_results.append(result)

    print("R@5:", metrics["R@5"])
    print("R@10:", metrics["R@10"])
    print("R@20:", metrics["R@20"])
    print("MRR:", metrics["MRR"])


# ==========================================
# 4. SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    by="R@10",
    ascending=False
)

project_root = Path(__file__).resolve().parents[2]

results_folder = project_root / "results"
results_folder.mkdir(parents=True, exist_ok=True)

output_file = (
    results_folder / "tasneem_tq1_bm25_tuning.csv"
)

results_df.to_csv(output_file, index=False)

print("\n========== FINAL TQ1 RESULTS ==========")
print(results_df.to_string(index=False))

if not results_df.empty:
    print("\nBest BM25 configuration:")
    print(results_df.iloc[0])

print(f"\nResults saved to: {output_file}")

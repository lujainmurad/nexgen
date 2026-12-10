
from pathlib import Path
from itertools import product
from collections import defaultdict
import re

import pandas as pd
from rank_bm25 import BM25Okapi
from nltk.stem import PorterStemmer
from tqdm import tqdm

from src.data import load_tables
from src.eval_retrieval import gold_sets, retrieval_metrics


# ==========================================
# 1. EXPERIMENTAL BM25 RETRIEVER
# ==========================================

TOKEN = re.compile(r"[a-z0-9]+")


class ExperimentalBM25:
    def __init__(self, paragraphs, k1=1.5, b=0.75, stemming=False):
        self.by_paper = {}
        self.k1 = k1
        self.b = b
        self.stemming = stemming
        self.stemmer = PorterStemmer()

        for paper_id, group in paragraphs.groupby("paper_id", sort=False):
            group = group.drop_duplicates("text")

            documents = group["text"].tolist()
            para_ids = group["para_id"].tolist()

            tokenized = [self.tokenize(text) for text in documents]

            self.by_paper[paper_id] = (
                para_ids,
                BM25Okapi(tokenized, k1=k1, b=b)
            )

    def tokenize(self, text):
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        tokens = [
            word for word in TOKEN.findall(text.lower())
            if word not in ENGLISH_STOP_WORDS
        ]

        if self.stemming:
            tokens = [self.stemmer.stem(word) for word in tokens]

        return tokens

    def rank(self, paper_id, question):
        para_ids, bm25 = self.by_paper[paper_id]

        scores = bm25.get_scores(self.tokenize(question))

        order = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        return [para_ids[i] for i in order]


# ==========================================
# 2. LOAD TEAM'S PROCESSED DEV DATA
# ==========================================

print("Loading QASPER development data...")

paragraphs, questions = load_tables("dev")

print("Development paragraphs:", len(paragraphs))
print("Development questions:", len(questions))

gold, evidence_stats = gold_sets(questions, paragraphs)

print("Evidence matching:", evidence_stats)
print("Questions with usable gold evidence:", len(gold))


# ==========================================
# 3. DEFINE CONFIGURATIONS
# ==========================================

k1_values = [1.2, 1.5, 2.0]
b_values = [0.3, 0.5, 0.75, 1.0]
stemming_values = [False, True]

configurations = list(
    product(k1_values, b_values, stemming_values)
)

print("Total configurations:", len(configurations))


# ==========================================
# 4. RUN BM25 EXPERIMENTS
# ==========================================

all_results = []

for k1, b, stemming in configurations:

    print(
        f"\nTesting k1={k1}, b={b}, "
        f"stemming={stemming}"
    )

    retriever = ExperimentalBM25(
        paragraphs,
        k1=k1,
        b=b,
        stemming=stemming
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

        rankings[question_id] = retriever.rank(
            paper_id,
            question.question
        )

    # Evaluate using the team's evaluation function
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
# 5. SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    by="R@10",
    ascending=False
)

project_root = Path(__file__).resolve().parents[2]

results_folder = project_root / "results"
results_folder.mkdir(parents=True, exist_ok=True)

output_file = results_folder / "tasneem_tq1_bm25_tuning.csv"

results_df.to_csv(output_file, index=False)

print("\n========== FINAL TQ1 RESULTS ==========")
print(results_df.to_string(index=False))

if not results_df.empty:
    print("\nBest BM25 configuration:")
    print(results_df.iloc[0])

print(f"\nResults saved to: {output_file}")

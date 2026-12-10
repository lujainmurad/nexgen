
import json
import time
from pathlib import Path

from sentence_transformers import CrossEncoder

from src.data import load_tables
from src.eval_retrieval import gold_sets, retrieval_metrics

# Project paths
project_root = Path(__file__).resolve().parents[2]

# Model
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

print("Loading QASPER development data...")
paragraphs, questions = load_tables("dev")

print("Loading hybrid retrieval candidates...")
with open(project_root / "results" / "hybrid_top20_dev.json", "r", encoding="utf-8") as f:
    hybrid_rankings = json.load(f)

# Map each paragraph ID to its text, within its paper
paragraph_lookup = {
    (row.paper_id, row.para_id): row.text
    for row in paragraphs.itertuples()
}

# Map question IDs to their question text and paper ID
question_lookup = {
    row.question_id: (row.paper_id, row.question)
    for row in questions.itertuples()
}

print("\nLoading MiniLM Cross-Encoder...")
start = time.time()
model = CrossEncoder(MODEL_NAME, max_length=512, device="cpu")
print(f"Model loaded in {time.time() - start:.1f} seconds")

print("\nReranking hybrid candidates...")

reranked = {}

for i, (question_id, candidate_ids) in enumerate(hybrid_rankings.items(), start=1):
    paper_id, question_text = question_lookup[question_id]

    valid_candidates = [
        para_id for para_id in candidate_ids
        if (paper_id, para_id) in paragraph_lookup
    ]

    passages = [
        paragraph_lookup[(paper_id, para_id)]
        for para_id in valid_candidates
    ]

    pairs = [
        (question_text, passage)
        for passage in passages
    ]

    scores = model.predict(
        pairs,
        show_progress_bar=False
    )

    ranked = sorted(
        zip(valid_candidates, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    reranked[question_id] = [
        para_id for para_id, score in ranked
    ]

    if i % 100 == 0:
        print(f"Processed {i}/{len(hybrid_rankings)} questions")

print("\nPreparing evaluation...")
gold, match_info = gold_sets(questions, paragraphs)

metrics = retrieval_metrics(reranked, gold)

print("\n========== MINILM RERANKER RESULTS ==========")
print("Evidence matching:", match_info)

for metric, value in metrics.items():
    print(f"{metric}: {value}")

# Save reranked results and metrics
results_folder = project_root / "results"
results_folder.mkdir(parents=True, exist_ok=True)

with open(results_folder / "tasneem_minilm_reranked_dev.json", "w", encoding="utf-8") as f:
    json.dump(reranked, f, ensure_ascii=False)

with open(results_folder / "tasneem_minilm_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print("\nMiniLM reranking completed!")
print("Saved reranked results and metrics in:", results_folder)

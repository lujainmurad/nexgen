
from pathlib import Path
import json
import time

from tqdm import tqdm

from src.data import load_tables
from src.retrieval import BM25Retriever, DenseRetriever, bm25_tokenizer, rrf


# ==========================================
# 1. LOAD QASPER DEV DATA
# ==========================================

print("Loading QASPER development data...")

paragraphs, questions = load_tables("dev")

print("Paragraphs:", len(paragraphs))
print("Questions:", len(questions))


# ==========================================
# 2. BUILD BM25
# ==========================================

print("\nBuilding BM25 retriever...")

bm25 = BM25Retriever(paragraphs, k1=2.0, b=0.5, tokenizer=bm25_tokenizer(True))

print("BM25 ready!")


# ==========================================
# 3. BUILD DENSE RETRIEVER
# ==========================================

print("\nBuilding Dense Retriever...")

start = time.time()

dense = DenseRetriever(paragraphs)

print(
    f"Dense index built in {time.time() - start:.1f} seconds"
)

# Save the dense index for future reuse
project_root = Path(__file__).resolve().parents[2]

processed_folder = project_root / "data" / "processed"
processed_folder.mkdir(parents=True, exist_ok=True)

dense.save(str(processed_folder / "dense_minilm_dev"))


# ==========================================
# 4. ENCODE QUESTIONS
# ==========================================

print("\nEncoding questions...")

question_vectors = dense.encode_questions(
    questions["question"].tolist()
)


# ==========================================
# 5. CREATE HYBRID TOP-20 RESULTS
# ==========================================

print("\nCreating hybrid retrieval results...")

hybrid_rankings = {}

for question, q_vec in tqdm(
    zip(questions.itertuples(), question_vectors),
    total=len(questions)
):

    bm25_results = bm25.rank(
        question.paper_id,
        question.question
    )

    dense_results = dense.rank(
        question.paper_id,
        q_vec=q_vec
    )

    hybrid_results = rrf(
        [bm25_results, dense_results],
        k=60
    )

    # Keep the top 20 paragraph IDs
    hybrid_rankings[question.question_id] = [
        para_id
        for para_id, score in hybrid_results[:20]
    ]


# ==========================================
# 6. SAVE RESULTS
# ==========================================

results_folder = project_root / "results"
results_folder.mkdir(parents=True, exist_ok=True)

output_file = results_folder / "hybrid_top20_dev.json"

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(hybrid_rankings, f, ensure_ascii=False)

print("\n================================")
print("HYBRID RETRIEVAL PREPARATION DONE")
print("================================")

print("Questions processed:", len(hybrid_rankings))
print("Paragraphs per question: up to 20")
print("Saved results to:", output_file)

# NexGen: everything we built, and how to answer questions about it

Read the overview first (5 minutes). The later sections explain each part in detail. Each one gives the file that does
the work and the result file behind each number, so you can check any answer before you give it.

## 1. Overview

**What it does.** Given a research paper and a question, NexGen finds the paragraphs that answer it, answers from
those paragraphs only, and cites them. If the paper does not contain the answer, it says "Unanswerable" (in the app:
"The paper does not answer this").

**Data.** QASPER (Allen AI): questions written by NLP researchers who read only the title and abstract, answered by
other researchers who read the full paper and marked the evidence paragraphs.

| split | papers | paragraphs | questions |
|---|---|---|---|
| train | 887 | 53,439 | 2,593 |
| dev | 281 | 15,195 | 1,005 |
| test | 416 | 22,695 | 1,451 |

There are four answer types: extractive (a span copied from the paper), abstractive (written in the annotator's
words), boolean (yes/no) and none (unanswerable). About 1 question in 10 is unanswerable.

**Pipeline.** Search → rank → read → (read the whole paper before refusing) → check.

**Final test-set result (run once, `results/final_scores_v2.csv`).**

| | Answer F1 | Evidence F1 | Extractive | Abstractive | Yes/no | Unanswerable | Abstention precision / recall | Refusals |
|---|---|---|---|---|---|---|---|---|
| plain RAG baseline | 51.56 | 54.91 | 53.69 | 21.39 | 56.72 | 90.96 | 0.196 / 0.908 | 454 |
| frozen v1 agent | 53.13 | 56.57 | 56.07 | 22.84 | 57.43 | 89.53 | 0.208 / 0.898 | 424 |
| **v2.2 agent (final)** | **57.87** | **58.17** | **61.12** | **25.68** | **79.05** | 76.47 | **0.367** / 0.704 | 188 |

## 2. How we measure

- **Answer F1:** the official QASPER scorer (`src/qasper_evaluator.py`, AllenAI's code, unchanged). It normalises
  both texts (lowercase, no punctuation or articles), computes word-overlap F1 against each annotator's answer, and
  keeps the best. Yes/no answers and "Unanswerable" must match exactly.
- **Evidence F1:** the same idea over the cited paragraphs versus the annotators' evidence paragraphs.
- **Abstention precision:** of the questions we refused, the share that are truly unanswerable.
  **Recall:** of the truly unanswerable questions, the share we refused.
  A question counts as unanswerable when most annotators say so (dev: 62 questions).
- **Retrieval:** Recall@K (is a gold paragraph in the top K) and MRR (the average of 1 / rank of the first gold
  paragraph). Computed in `src/eval_retrieval.py`.
- **Splits:** train is used only for fine-tuning the reranker. Every design choice was made on dev, or on
  `dev_mini` (300 dev questions) for the quick comparisons. Test was run once per system at the end.
  The frozen v1 test run records the commit it ran (4981797, `results/final_scores_v1.csv`).

## 3. Each component

### 3.1 Data (`src/data.py`)

This module downloads QASPER v0.3 and flattens each paper into one row per paragraph (paper id, section, text). Figure
and table captions are kept as paragraphs that start with "FLOAT SELECTED". It writes the processed tables, which the
team shares on Drive. Always load them with `load_tables(split)`: plain `pd.read_json` turns IDs such as `1909.00430`
into numbers and loses papers.

### 3.2 Retrieval (`src/retrieval.py`; settings in `src/config.py`)

- **BM25** keyword search over the paragraphs of the asked paper only (k1 = 1.5, b = 0.75).
- **Dense search** with `sentence-transformers/all-MiniLM-L6-v2` embeddings in a FAISS index. The index is saved, so
  it is built only once.
- **Hybrid:** the two rankings are merged with Reciprocal Rank Fusion: each paragraph scores the sum of
  1 / (60 + rank) over both lists. This rewards paragraphs that rank well in both, with no score scaling needed.
- The top 20 (`RETRIEVE_K`) go to the reranker.

### 3.3 Reranker (`src/rerank.py`, `src/make_pairs.py`, notebooks 03 and 04)

- **Model:** the cross-encoder `cross-encoder/ms-marco-MiniLM-L6-v2`. It reads the question and the paragraph
  together and outputs one relevance score, which is more accurate than comparing two separate embeddings.
- **Fine-tuning (LH13):** we trained it on the QASPER train split only. Each training row is (question, gold paragraph,
  label 1) or (question, hard negative, label 0). A hard negative is a paragraph from the same paper that BM25 ranks
  high but no annotator marked. The single top-ranked BM25 paragraph is skipped, because annotators mark minimal
  evidence and that paragraph is often an unmarked answer.
- **Decision (TQ4), dev, `results/tq4_reranker_dev.csv`:**

| | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| hybrid order, no reranker | 0.252 | 0.497 | 0.624 | 0.420 |
| pretrained MiniLM | 0.339 | 0.597 | 0.702 | 0.502 |
| fine-tuned MiniLM (kept) | 0.380 | 0.631 | 0.731 | 0.535 |

The checkpoint is on Drive at `NexGen_Group9/07_Models/reranker-final`. Without it, the code falls back to the
pretrained model.

### 3.4 The language model (`src/llm.py`)

- **Model:** Gemini 3.5 Flash-Lite through Google's OpenAI-compatible API. The same client also talks to Groq, Ollama
  or vLLM.
- **Prompts** ask for JSON answers, so every reply is parsed the same way.
- **Request rules:** 60-second timeout. Retries only on rate limits and server errors, never on errors like 403
  billing, so a run fails fast instead of hanging.
- **Model comparison (LH7/GA4), dev_mini, identical evidence for both:**
  - Gemini Flash-Lite: Answer F1 44.9.
  - Open model Qwen3-4B-Instruct (4-bit, T4 GPU): Answer F1 38.4, 2.6 s per answer.
  - We kept Gemini; it costs about $0.31 per 1,000 answers.
  - Files: `results/ga4_model_comparison.csv`, `results/llm_compare_*.json`.

### 3.5 The agent (`src/agent.py`, a LangGraph state graph)

**Frozen v1 (judge + writer).** The steps are: retrieve, rerank, then an LLM judge decides whether the 5 paragraphs
are enough. If not, the question is rewritten and retrieval runs again (up to 2 times). If the judge says yes, an LLM
writer answers. If the judge still says no, the agent abstains.

- LH5 tested an abstention threshold on the reranker's top score (`results/abstention_sweep_dev.csv`, figure
  `figures/abstention_threshold.png`). The judge alone scored best (`results/lh5_rules_dev_mini.csv`), so no threshold
  is used.

**Why v1 refused too much (the root-cause study).** On dev, v1 refused 299 of 1,005 questions and only 16% of those
refusals were right. We traced every refusal:

- **Judge/writer disagreement.** The judge refused 137 times (26% right). The writer refused 162 times *after the
  judge had accepted the evidence* (7% right). Two calls disagreeing on the same paragraphs was the largest cause.
- **The final agent still refused 138 answerable questions:**
  - in 112, the gold paragraph had been shown to the model (a reading failure, not a search failure);
  - in 12, the evidence was a figure or table;
  - in 7, the gold paragraph was in the top 20 but was not reranked into the top 5;
  - in 7, it was never retrieved.
- **The labels are noisy.** If a question counts as unanswerable when *any* annotator says so, v1's precision rises
  from 0.157 to 0.294 on dev. Part of the "wrong refusals" are real disagreements among annotators.

**v2: one reader.** The judge and the writer are replaced by a single "read" call. It returns either an answer with
citations or "search again with this rewritten question". The disagreement cannot happen any more.

**v2.1: the last round must decide.** On the final round the prompt removes the search option: answer, or say
Unanswerable.

**v2.2: read the whole paper before refusing.** If the agent is about to refuse, it gives the model the full paper
(up to 300,000 characters) once and asks for an answer with citations. It refuses only if the paper does not contain
the answer. This fixes the "gold paragraph never retrieved" cases and some reading failures.

The changes on dev (`results/v22_dev.csv`):

| | Answer F1 | Evidence F1 | Yes/no F1 | Refusals | Abstention precision / recall |
|---|---|---|---|---|---|
| frozen v1 | 45.59 | 51.73 | 45.28 | 299 | 0.157 / 0.758 |
| v2 | 48.07 | 52.31 | 54.05 | 178 | 0.225 / 0.645 |
| v2.1 | 49.57 | 51.88 | 65.14 | 159 | 0.233 / 0.597 |
| v2.2 | 50.85 | 51.62 | 74.77 | 112 | 0.286 / 0.516 |

The rule was fixed before looking at the results: keep a change only if Answer F1 rises on dev. The trade-off is
visible: fewer refusals means more truly unanswerable questions get answered (recall falls).

### 3.6 The checker (`src/verify.py`, GA2)

- **NLI checker:** the model `cross-encoder/nli-deberta-v3-base` asks whether a cited paragraph entails "question +
  answer".
- **Checker study** (`results/checker_study_dev.csv`):
  - NLI cannot separate right answers from wrong ones (AUC 0.46, about chance). This held for every way of phrasing
    the claim we tried.
  - Short extracted answers like "6 layers" are not sentences an NLI model can judge.
- **What the system does now:** an answer counts as supported if NLI agrees *or* at least 80% of the answer's words
  appear in the cited text.
- **Use:** the result is shown in the app as "verified", and the agent uses it to decide whether to retry. It is a
  weak signal, and we say so.

### 3.7 The web app (`api/main.py`, `web/`, `src/papers.py`)

- **Backend:** FastAPI.
  - `/api/papers` searches the library (titles and abstracts).
  - `/api/papers/{id}` returns a paper.
  - `/api/upload` accepts a PDF.
  - `/api/ask` answers; `/api/ask/stream` sends each agent step as it happens (server-sent events).
- **Uploads:** PDFs are parsed with PyMuPDF into sections and paragraphs. Headings are detected by font size and
  boldness. The paper gets its own small BM25 + dense index, so the agent treats it exactly like a QASPER paper.
- **Frontend:** plain HTML/JS. It has a library, an upload area, a streaming steps list, citation chips that open the
  reader at the highlighted paragraph, and a "verified" badge.
- **Errors:** visitors see a plain message; the details go to the server log. The API key is never sent to the
  browser.
- **Hosting:**
  - Tonight: Colab GPU (`notebooks/13_web_app_demo.ipynb`).
  - Ready but not yet deployed: `Dockerfile` and `deploy/huggingface/` for a public Hugging Face Space.

### 3.8 MCP server (`src/mcp_server.py`, LH12, GA3)

It exposes three tools to any MCP client, such as Claude Desktop:

- `search_papers`: finds papers. It uses AA3's paper index when available, otherwise the library search.
- `get_paper`: returns a paper's text.
- `get_evidence`: hybrid retrieval plus reranking for a question.

A recorded session is in `results/lh12_mcp_trace.json`.

### 3.9 Error analysis of v1 (LH10, `results/agent_error_causes.csv`, test)

| outcome | share |
|---|---|
| ok | 61.7% |
| writer declined | 14.3% |
| judge declined | 8.8% |
| wrong answer, evidence missed | 7.9% |
| wrong answer, evidence found | 6.6% |

The two "declined" rows (23%) are what v2 targeted.

## 4. Likely questions and short answers

- **Why not just raise or lower a refusal threshold?** We tried one on the reranker score (LH5). Unanswerable and
  answerable questions get similar top scores (`figures/abstention_threshold.png`), so no threshold separates them.
  The refusals came from the model's reading, so we fixed the reading.
- **Is the test set contaminated?** No. All choices were made on dev or dev_mini. Each system was run on test once,
  after its design was fixed; the v1 run records its commit (4981797).
- **Why did abstention recall drop?** We traded it on purpose: v1 refused 424 times to catch about 90% of the roughly 98
  unanswerable test questions, and 79% of its refusals were wrong. v2.2 refuses 188 times, and 37% of those refusals are
  right. Overall answer quality rose by 4.7 F1.
- **Why is yes/no so much better (57 → 79)?** v1 often refused yes/no questions when the evidence was indirect. v2's
  reader must commit to Yes or No when the paper discusses the point.
- **Why is abstractive F1 low?** The scorer counts word overlap with the annotator's own wording. A correct answer in
  different words scores low. This is a known limit of QASPER's metric; RAGAS and the manual review address it.
- **Doesn't reading the whole paper make retrieval pointless?** It is used only when the agent would otherwise refuse
  (a small share of questions). Normal questions use 5 paragraphs, which is faster, cheaper, and gives precise
  citations.
- **Why Gemini and not an open model?** On the same evidence, Gemini Flash-Lite scored 44.9 Answer F1 against 38.4 for
  Qwen3-4B. It is also cheap: all of our development and test runs together cost about $5.
- **Why MiniLM for retrieval?** It is small enough to index every dev and test paper on a free GPU in minutes. Most of
  the quality gain came from the fine-tuned reranker on top of it.
- **What does "verified" mean in the app?** The cited text supports the answer, by NLI or by word overlap. It is a
  check, not a guarantee.
- **How much did it cost?** About $5 of Gemini for everything (one full test run of v2.2 is well under $1).

## 5. Where everything is

| What | Where |
|---|---|
| Code | `src/`, `api/`, `web/`; settings in `src/config.py` |
| Notebooks, one per task | `notebooks/` (03 reranker, 04 reranker decision, 05 abstention, 06 open LLM, 07 agent, 08–11 runs and analysis, 13 web app on Colab, 14 demo) |
| Scripts that produced the v2 results on Colab | `scripts/colab/` |
| All result tables and predictions | `results/` |
| Status, demo script, what is left | `STATUS.md`, `docs/SUPERVISOR_UPDATE.md` |
| Branch and pull request | `v2-full-system`, PR #9 (not yet merged into main) |

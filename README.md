# NexGen (SIC Group 9): evidence-grounded question answering over research papers

We answer questions about a scientific paper (QASPER dataset) by finding the paragraphs that hold the
answer, then asking an LLM to answer from those paragraphs only, with citations, or to say
"Unanswerable".

## Results on the held-out test set (416 papers, 1,451 questions, each system run once)

| System | Answer F1 | Evidence F1 | Evidence F1, text-only gold | Yes/no F1 | Refusals | Abstention precision / recall |
|---|---|---|---|---|---|---|
| plain RAG (baseline) | 51.56 | 54.91 | 59.11 | 56.72 | 454 | 0.20 / 0.91 |
| frozen v1 agent (tag `v1.0-frozen`) | 53.13 | 56.57 | 60.56 | 57.43 | 424 | 0.21 / 0.90 |
| **v2.2 agent** (final system, served by the web app) | **57.87** | **58.17** | **60.82** | **79.05** | **188** | **0.37** / 0.70 |

Scored with AllenAI's official QASPER evaluator (`src/evaluate.py`); `results/final_test_results.csv`. Every
setting was chosen on dev. Plain RAG and the frozen v1 agent were run on test once, on Dec 13; the agent was then
improved on dev only (v2 to v2.2, notebook 12) and v2.2 was run on test once, so v1 is the strictly held-out
result. Per answer type and evidence location: `results/rt5_by_type.csv`, `results/rt5_by_location.csv`.

Live demo: <https://nexgen-s7uadw52za-uc.a.run.app> (Google Cloud Run; the site asks for a password, which the
team shares with reviewers).

## Team (Group 9)

| Member | Role |
|---|---|
| Ghalib Abu Jafar | Team leader; answer generation with citations, NLI check, LLM comparison, MCP server, FastAPI backend |
| Lojain Hamdan | Agent and workflow; repository, retrieval baselines and dense-retrieval experiments, reranker fine-tuning, integration, test runs, error analysis, web app and Cloud Run |
| Tasneem Qawasmi | Data tables, quality checks and EDA; BM25 and fusion tuning, pretrained rerankers, reranker selection |
| Randa Taji | RAGAS faithfulness, results by question type, Streamlit interface |
| Marian Wahab | Evaluation package, ablation study, review sheet, Docker and integration tests |

## Data

The processed tables are on Google Drive, so no one has to rebuild them:
[processed QASPER tables](https://drive.google.com/drive/folders/17jfCQ8PloacLnfhVYr2EPuGUO6sSOFEX?usp=sharing)
(`paragraphs_{train,dev,test}.parquet`, `questions_{train,dev,test}.jsonl`, `questions_dev_mini.jsonl`,
`data_quality_report.csv`). Put them in `data/processed/`.

To rebuild them instead:

```python
import sys; sys.path.insert(0, "src")
from data import download, save_all
download(); save_all()
```

Always load them with `load_tables(split)` from `src/data.py`. Reading the questions file with plain
`pd.read_json` turns paper IDs such as `1909.00430` into numbers and silently loses papers.

`data/`, `*.faiss`, `.env` and virtual environments are never committed (see `.gitignore`).

## Code

| File | What it does |
|---|---|
| `src/data.py` | Downloads QASPER and builds the paragraph and question tables |
| `src/retrieval.py` | BM25, dense retrieval (MiniLM + FAISS), hybrid with Reciprocal Rank Fusion |
| `src/eval_retrieval.py` | Maps gold evidence to paragraphs; Recall@K, Hit@K, MRR; prediction files for the evaluator |
| `src/llm.py` | One client for Gemini, Groq, Ollama or vLLM (all speak the OpenAI chat protocol) |
| `src/qasper_evaluator.py` | AllenAI's official QASPER scorer, unchanged |
| `src/evaluate.py` | MW1: scores any predictions file (official metrics + abstention); logs to `results/log.csv` |
| `src/config.py`, `src/stubs.py` | LH2: every frozen setting in one place; the integration contract |
| `src/rerank.py`, `src/generate.py`, `src/verify.py` | the fine-tuned cross-encoder (LH13/TQ4), the cited-answer writer (GA1), the NLI checker (GA2) |
| `src/agent.py`, `src/run_test.py` | the LangGraph agent (v1 frozen, v2.2 final; `NEXGEN_AGENT`) and the resumable test runner |
| `src/mcp_server.py`, `src/build_paper_index.py` | GA3/LH12 MCP tools; AA3 paper-search index over titles and abstracts |
| `src/compare_llms.py`, `src/sft.py` | GA4/LH7 LLM comparison on frozen evidence; LH6 QLoRA training data and the local-model client |
| `src/faithfulness.py`, `src/ragas_test.py` | RT7 RAGAS faithfulness (Gemini judge); MW7 on 300 answered test answers |
| `src/ablation.py`, `src/manual_review.py` | MW4 ablation runner; MW5 review sheet (50 answers, rubric) |
| `src/embed_compare.py`, `src/finetune_dense.py` | AA1 embedding models compared; AA2 MiniLM fine-tuned with MNRL |
| `src/tune_retrieval.py` | TQ1 BM25 and fusion grids; TQ2 pretrained and fine-tuned rerankers compared |
| `src/test_retrieval_rows.py`, `src/retrieval_errors.py` | AA5/TQ5 retrieval-only test rows; TQ6 never retrieved vs ranked too low |
| `src/train_classifier.py`, `src/classify.py` | RT2 TF-IDF + logistic regression and RT3 Keras BiLSTM question-type classifiers |
| `src/results_by_type.py`, `src/final_tables.py` | RT5 scores by answer type and evidence location; MW7 final tables |
| `src/log_mlflow.py` | MW11: every results table mirrored into MLflow |
| `api/`, `web/`, `ui/` | GA5 FastAPI backend; the web interface; RT4 Streamlit interface |
| `docker/`, `tests/` | MW6 Docker compose (API + Streamlit) and the API integration tests |
| `notebooks/` | One notebook per task |
| `results/`, `figures/` | Scores and charts |

## Setup (Colab)

```python
!git clone https://github.com/lujainmurad/nexgen.git
%cd nexgen
!pip install -q -r requirements.txt
import sys; sys.path.insert(0, "src")
```

API keys go in Colab Secrets (key icon, e.g. `GEMINI_API_KEY`) or a local `.env`, never in code.

The reranker is the LH13 fine-tuned model (`RERANKER = "checkpoints/reranker-final"` in `src/config.py`).
`checkpoints/` is not committed: copy it from the team Drive before running the agent, the API or the test run:

```python
!mkdir -p checkpoints && cp -r "/content/drive/MyDrive/NexGen_Group9/07_Models/reranker-final" checkpoints/
```

## GA3 MCP server

Install the project requirements and run `python src/mcp_server.py` from the repository root.
To call the tools interactively, run `npx @modelcontextprotocol/inspector python src/mcp_server.py`.

| Tool | Required data |
|---|---|
| `get_paper` | Dev and test QASPER JSON in `data/raw/` |
| `search_papers` | AA3's `paper_index.faiss` and `paper_index_ids.parquet` in `data/processed/`. The embedding model and query prefix must match the AA3 index. |
| `get_evidence` | Processed dev and test tables. The shared retriever builds its dense index on first use if needed. Pass `rerank=false` to return the hybrid retrieval results directly. |

Build the AA3 paper index from the repository root after placing the dev and
test QASPER JSON files in `data/raw/`:

```powershell
python src/build_paper_index.py
```

This writes `data/processed/paper_index.faiss` and `paper_index_ids.parquet`
using titles and abstracts with the configured dense model. Rebuild both files
after changing the model, prefixes, or source data, then restart the MCP server
to load the new index.

## GA4 model comparison

Place the shared `questions_dev_mini.jsonl` in `data/processed/`. Freeze the
retrieved and reranked evidence once from the repository root, then give the
same evidence file to every model runner.

```powershell
python src/compare_llms.py freeze
python src/compare_llms.py run --out results/llm_compare_gemini.jsonl
```

The Gemini run reads `GEMINI_API_KEY` from the environment. It writes
predictions and a metrics JSON with official QASPER scores, timing and token
usage. For a local Qwen client, import `run_model` and pass the same frozen
evidence file. Use `score_predictions` to score its predictions on those IDs.
Use score_faithfulness with the shared RT7 RAGAS judge to score cited answers.

## The web app (GA5 API + interface)

`api/main.py` serves the whole product: a library of the 697 QASPER dev and test papers, **PDF upload**
(any paper: it is parsed with PyMuPDF into sections and paragraphs and gets its own BM25 + dense index),
and answers with their cited paragraphs, streamed step by step. `web/` is the interface: a library on the
left, the conversation in the middle, and a reader on the right that opens at the cited paragraph.

```bash
pip install -r requirements-web.txt
python scripts/prepare.py                      # QASPER papers, the dense index, the models (once)
GEMINI_API_KEY=... uvicorn api.main:app --port 7860
```

Then open <http://localhost:7860>. The API is documented at `/docs`:

| Endpoint | What it does |
|---|---|
| `GET /api/health` | `ok` once the models are loaded; questions asked today |
| `GET /api/papers?q=&limit=` | the library; with `q`, keyword + semantic search over titles and abstracts |
| `GET /api/papers/{id}` | title, abstract and every paragraph, for the reader |
| `POST /api/upload` | a PDF (multipart, up to 25 MB) → a new paper in the library |
| `POST /api/ask` | `{paper_id, question}` → answer, cited paragraphs, checker verdict, trace |
| `POST /api/ask/stream` | the same, as server-sent events: one `step` per agent step, then `answer` |
| `GET /health`, `GET /papers`, `POST /ask` | GA5's original endpoints, unchanged |

Settings are environment variables: `GEMINI_API_KEY` (required), `APP_PASSWORD` (if set, the site asks for
it), `NEXGEN_RATE` (questions per visitor per hour, default 30), `NEXGEN_DAILY_LIMIT` (questions per day for
the whole site, default 400: a spending cap), `NEXGEN_AGENT` (1 or 2, the agent version).

### Deploying it

The `Dockerfile` builds a self-contained image (CPU only; the models and the index are built in):

```bash
docker build -t nexgen . && docker run -p 7860:7860 -e GEMINI_API_KEY=... nexgen
```

It runs on any host that runs containers; the live site uses Google Cloud Run (see Releases), with the image
built by `gcloud builds submit` (`.gcloudignore` sends the fine-tuned reranker in `checkpoints/` along). For
**Hugging Face Spaces** (Docker Spaces need a PRO account): create a Space with the **Docker** SDK, upload the two
files in `deploy/huggingface/` (they build the image from this repository), and add `GEMINI_API_KEY` as a
secret in the Space settings. The fine-tuned reranker is used when `NEXGEN_RERANKER_URL` points to a zip
of `checkpoints/reranker-final`; without it the server uses the pretrained reranker it was tuned from.

Uploaded papers are kept in `data/uploads/` for the life of the container.

## Notebooks, one per task

Each notebook runs top to bottom in a fresh Colab session (the first cell clones this repository and mounts the team
Drive) and is saved with its outputs; each task notebook ends with a "Reading the results" cell on the numbers it
produced. Notebooks 13 and 14 start the web app for a live demo, so they are kept without outputs. Notebooks 08–26 were
run on 17 Dec by `scripts/colab/run_task_notebooks.py`, which saves each one with its outputs.

| Notebook | Task | What it shows |
|---|---|---|
| `01_data_and_eda` | A1–A4 | QASPER tables, quality checks, six EDA figures |
| `02_retrieval_and_plain_rag` | B2–B8 | BM25, dense, hybrid retrieval; the first answers (plain RAG) |
| `03_LH13_reranker_finetuning` | LH13 | fine-tuning the cross-encoder on the LH3 pairs |
| `04_TQ4_reranker_decision` | TQ4 | keep the fine-tuned reranker? (yes) |
| `05_LH5_abstention` | LH5 | score threshold vs LLM judge for refusing to answer |
| `06_LH7_open_llm_writer` | LH7 | Qwen3-4B in 4-bit against Gemini as the answer writer |
| `06_gpu_runs_lh8_mw10_lh10_lh12` | LH13, TQ4, LH5, LH7, LH12 | the original combined GPU notebook (Dec 11–13), kept with its outputs as the record of those runs; notebooks 03–11 split it into one task each |
| `07_LH4_agent` | LH4 | the LangGraph agent and its first scores |
| `08_LH8_integration_dev_run` | LH8 | the frozen v1 agent on all dev questions |
| `09_LH9_MW10_test_run` | LH9, MW10 | the frozen test run: v1 agent and plain RAG |
| `10_LH10_error_analysis` | LH10 | why v1 refused or erred, from its traces |
| `11_LH12_mcp_tools` | LH12 | the agent retrieving through the MCP server |
| `12_v2_agent_fewer_refusals` | v2–v2.2 | the agent versions on dev, why v2.2 still refuses, the final test scores |
| `13_web_app_demo`, `14_demo` | GA5, demo | the web app and the agent run from Colab |
| `15_final_runs` | AA1, AA2, AA5, TQ5, TQ6, RT2, RT3, MW4, MW6, MW7 | the remaining tasks in one run on Dec 17 (outputs saved); notebooks 17–26 give each its own notebook |
| `16_LH6_qlora` | LH6 | QLoRA fine-tuning of Qwen3-4B and its score on the GA4 evidence |
| `17_AA1_embedding_models` | AA1 | four embedding models on dev, alone and fused with BM25 |
| `18_AA2_dense_finetuning` | AA2 | MiniLM fine-tuned on the QASPER training pairs |
| `19_TQ1_TQ2_bm25_fusion_rerankers` | TQ1, TQ2 | BM25 (k1, b, stemming) and fusion grids; three rerankers |
| `20_RT2_RT3_question_type_classifier` | RT2, RT3 | TF-IDF + logistic regression and a Keras BiLSTM |
| `21_MW1_evaluation_package` | MW1 | `score()` against the official evaluator, the command line and the log |
| `22_MW4_ablation` | MW4 | what each component adds, on dev_mini |
| `23_AA5_TQ5_TQ6_test_retrieval` | AA5, TQ5, TQ6 | retrieval-only test rows; evidence never retrieved vs ranked too low |
| `24_RT5_results_by_type` | RT5 | test scores by answer type and evidence location |
| `25_MW2_MW5_MW7_final_results` | MW2, MW5, MW7, MW11 | final tables, RAGAS, the two-rater review sheet and agreement, MLflow |
| `26_MW6_MW8_integration_tests` | MW6, MW8 | the API tests and the Streamlit interface against the final system |

Notebooks 08–11 rescore the saved answers for free (`RUN = False`), and so do 22 and 25 for their Gemini calls; set
`RUN = True` to call Gemini again.

## Reproducing every result

Set up as above (Colab with a T4 for the GPU rows), with `GEMINI_API_KEY` in Colab Secrets. Saved predictions are
never regenerated for the test set: test was answered once, by the frozen code.

| Task | Command | Writes |
|---|---|---|
| MW1 | `python src/evaluate.py results/test_v22_agent.jsonl --split test [--text_evidence_only]` | a row in `results/log.csv` |
| MW7 | `python src/final_tables.py` | `results/final_test_results.csv`, `results/final_combined_results.csv` |
| MW7 RAGAS | `pip install -r requirements-rt.txt && python src/ragas_test.py` | `results/ragas_test_300*.{csv,json}` |
| MW4 | `python src/ablation.py --split dev --mini` (notebook 15 ran the LLM calls 12 at a time) | `results/ablation_dev_mini.csv` |
| MW5 | `python src/manual_review.py results/test_v22_agent.jsonl --split test` | `results/review_sheet.csv` (two raters per answer) |
| MW5 agreement | `from manual_review import agreement; agreement()` once both raters have filled the sheet | Cohen's kappa per judgement |
| TQ1, TQ2 | `python src/tune_retrieval.py` (GPU for the rerankers) | `results/tq1_bm25_tuning.csv`, `results/tq1_fusion_tuning.csv`, `results/tq2_rerankers.csv` |
| AA1 | `python src/embed_compare.py` (GPU) | `results/aa1_embedding_comparison.csv` |
| AA2 | `python src/finetune_dense.py` (GPU) | `results/aa2_dense_finetuning.csv` |
| AA5, TQ5 | `python src/test_retrieval_rows.py` | `results/test_retrieval_rows.csv` |
| TQ6 | `python src/retrieval_errors.py` (after AA5) | `results/tq6_retrieval_errors.csv`, `results/tq6_examples.csv` |
| RT2, RT3 | `python src/train_classifier.py` | `results/rt2_rt3_classifier.csv`, `figures/qtype_confusion_*.png` |
| RT5 | `python src/results_by_type.py` | `results/rt5_by_*.csv`, `figures/errors_by_type_and_location.png` |
| LH6 | notebook `16_LH6_qlora` (T4, about 45 minutes) | `results/lh6_qlora.csv`, `figures/lh6_qlora_loss.png` |
| MW11 | `pip install mlflow && python src/log_mlflow.py`, then `mlflow ui --backend-store-uri sqlite:///mlflow.db` | `mlflow.db` (not committed) |

The frozen system uses MiniLM for dense retrieval and no question-type classifier (`USE_STUBS` in `src/config.py`):
AA1, AA2 and RT2/RT3 are reported as separate studies and were not switched in after the freeze.

## Docker compose and integration tests (MW6)

```bash
cp .env.example .env                                   # GEMINI_API_KEY, and APP_PASSWORD if the API should ask for one
docker compose -f docker/docker-compose.yml up --build -d
NEXGEN_API=http://localhost:8000 python -m pytest -v tests/test_api_integration.py
```

The API is the repository's `Dockerfile` (the image Cloud Run serves) on <http://localhost:8000/docs>, the
Streamlit interface (RT4) is on <http://localhost:8501>. The seven tests: `/health`, five known dev questions (two
extractive, one abstractive, one yes/no, one unanswerable: `tests/known_questions.jsonl`, made by
`tests/generate_known_questions.py`) and an unknown paper (404). Where Docker is not available (Colab), notebook 26
starts the same API with uvicorn and runs the same tests, then opens the Streamlit page with Streamlit's test runner.

## Releases

- `v1.0-frozen`: the frozen v1 system (commit `4981797`), the one the dev run (LH8) and the first test run (MW10) used.
- `v1.0`: the final validated release on `main` (v2.2 agent, all task scripts and results). After it, bug fixes only.

The live site runs this image on Google Cloud Run (`us-central1`), with `GEMINI_API_KEY` and `APP_PASSWORD` from
Secret Manager (`deploy/cloudrun/set_secrets.sh`) and a daily question cap.

## Limitations

The system reads paragraph text and captions, not the contents of tables and figures (questions whose evidence is a
table or figure score lowest: `results/rt5_by_location.csv`). Abstractive answers stay weak, and the NLI checker is
a weak signal of correctness (`results/checker_study_dev.csv`).

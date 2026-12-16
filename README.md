# NexGen (SIC Group 9): evidence-grounded question answering over research papers

We answer questions about a scientific paper (QASPER dataset) by finding the paragraphs that hold the
answer, then asking an LLM to answer from those paragraphs only, with citations, or to say
"Unanswerable".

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

It runs on any host that runs containers (Hugging Face Spaces, Render, Railway, Fly.io, Google Cloud Run).
For a free public site on **Hugging Face Spaces**: create a Space with the **Docker** SDK, upload the two
files in `deploy/huggingface/` (they build the image from this repository), and add `GEMINI_API_KEY` as a
secret in the Space settings. The fine-tuned reranker is used when `NEXGEN_RERANKER_URL` points to a zip
of `checkpoints/reranker-final`; without it the server uses the pretrained reranker it was tuned from.

Uploaded papers are kept in `data/uploads/` for the life of the container.

## Notebooks, one per task

| Notebook | Task | What it shows |
|---|---|---|
| `01_data_and_eda` | A1–A4 | QASPER tables, quality checks, six EDA figures |
| `02_retrieval_and_plain_rag` | B2–B8 | BM25, dense, hybrid retrieval; the first answers (plain RAG) |
| `03_LH13_reranker_finetuning` | LH13 | fine-tuning the cross-encoder on the LH3 pairs |
| `04_TQ4_reranker_decision` | TQ4 | keep the fine-tuned reranker? (yes) |
| `05_LH5_abstention` | LH5 | score threshold vs LLM judge for refusing to answer |
| `06_LH7_open_llm_writer` | LH7 | Qwen3-4B in 4-bit against Gemini as the answer writer |
| `07_LH4_agent` | LH4 | the LangGraph agent and its first scores |
| `08_LH8_integration_dev_run` | LH8 | the frozen system on all of dev |
| `09_LH9_MW10_test_run` | LH9 / MW10 | the held-out test run, agent vs plain RAG, against the targets |
| `10_LH10_error_analysis` | LH10 | every test mistake by cause; would refusing less help? |
| `11_LH12_mcp_tools` | LH12 | the agent with its retrieval through the MCP server |
| `12_v2_refusal_fix` | after LH10 | why the agent refused answerable questions, and the fix |
| `13_web_app_test` | GA5, deployment | the web server on a clean machine: upload, ask, stream |
| `14_demo` | demo | asking the system questions in Colab |

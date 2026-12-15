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

## GA5 HTTP API

Install the project requirements, place the QASPER dev and test JSON files in
`data/raw/`, and run this from the repository root:

```powershell
python -m uvicorn api.main:app --port 8000
```

Open the interactive docs at <http://localhost:8000/docs>.

- `GET /health` returns the number of indexed papers.
- `GET /papers?split=dev&limit=5` lists paper IDs and titles.
- `POST /ask` accepts JSON with `paper_id` and `question`. It returns the
  agent result and elapsed seconds. Invalid requests return 422, unknown
  paper IDs return 404, and valid requests return 503 until the agent is available.

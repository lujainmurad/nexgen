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

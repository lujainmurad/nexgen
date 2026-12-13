"""Expose the QASPER paper and evidence tools over MCP stdio."""
import json
import os
from functools import lru_cache
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from pydantic import PositiveInt

import config

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
mcp = FastMCP("qasper-tools")


@lru_cache(maxsize=1)
def papers() -> dict:
    """Load raw dev and test records by paper ID."""
    records = {}
    for split in ("dev", "test"):
        with (DATA / "raw" / f"qasper-{split}-v0.3.json").open(encoding="utf-8") as source:
            records.update(json.load(source))
    return records


@lru_cache(maxsize=1)
def paper_index():
    """Load the AA3 title and abstract index in FAISS row order."""
    import faiss
    import pandas as pd
    from sentence_transformers import SentenceTransformer

    path = DATA / "processed"
    index = faiss.read_index(str(path / "paper_index.faiss"))
    ids = pd.read_parquet(path / "paper_index_ids.parquet")
    if len(ids) != index.ntotal:
        raise ValueError("The AA3 paper index and metadata have different row counts.")
    return index, ids, SentenceTransformer(config.DENSE_MODEL)


@mcp.tool()
def search_papers(query: str, k: PositiveInt = 5) -> list[dict]:
    """Find papers by title and abstract. Return paper IDs, titles and scores."""
    if not (DATA / "processed" / "paper_index.faiss").exists():      # no AA3 index: the web app's search
        from papers import store
        return [{"paper_id": p["paper_id"], "title": p["title"], "score": round(p["score"], 4)}
                for p in store().search(query, k)]
    index, ids, model = paper_index()
    embedding = model.encode(
        [config.QUERY_PREFIX + query], normalize_embeddings=True, convert_to_numpy=True
    ).astype("float32")
    scores, rows = index.search(embedding, k)
    matches = []
    for score, row in zip(scores[0], rows[0]):
        if row >= 0:
            paper = ids.iloc[row]
            matches.append({
                "paper_id": str(paper.paper_id),
                "title": paper.title,
                "score": round(float(score), 4),
            })
    return matches


@mcp.tool()
def get_paper(paper_id: str) -> dict:
    """Return the title, abstract and section names for one paper."""
    paper = papers().get(paper_id)
    if paper is None:
        return {"error": f"unknown paper_id {paper_id}"}
    return {
        "paper_id": paper_id,
        "title": paper["title"],
        "abstract": paper["abstract"],
        "sections": [section["section_name"] for section in paper["full_text"]],
    }


@mcp.tool()
def get_evidence(
    paper_id: str, question: str, k: PositiveInt = 5, rerank: bool = True
) -> list[dict]:
    """Return up to k passages for one paper, with optional cross-encoder reranking."""
    from retrieval import retrieve

    if not rerank:
        return retrieve(paper_id, question, k)

    from rerank import rerank as rerank_passages

    candidates = retrieve(paper_id, question, max(config.RETRIEVE_K, k))
    return rerank_passages(question, candidates, k)


if __name__ == "__main__":
    # The shared retriever resolves its data paths relative to the project root.
    os.chdir(ROOT)
    mcp.run(transport="stdio")

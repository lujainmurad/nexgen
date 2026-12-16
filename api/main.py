"""GA5 HTTP entry point for the NexGen paper question-answering agent."""

import json
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, StringConstraints

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

app = FastAPI(title="NexGen: evidence-grounded question answering")


@lru_cache(maxsize=1)
def papers() -> dict[str, dict[str, str]]:
    records = {}
    for split in ("dev", "test"):
        path = ROOT / "data" / "raw" / f"qasper-{split}-v0.3.json"
        with path.open(encoding="utf-8") as source:
            for paper_id, paper in json.load(source).items():
                records[paper_id] = {"paper_id": paper_id, "title": paper["title"], "split": split}
    return records


class Question(BaseModel):
    paper_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]


@app.get("/health")
def health():
    return {"status": "ok", "papers": len(papers())}


@app.get("/papers")
def list_papers(split: Literal["dev", "test"] = "dev", limit: Annotated[int, Query(ge=1)] = 500):
    return [paper for paper in papers().values() if paper["split"] == split][:limit]


@app.post("/ask")
def ask(q: Question):
    if q.paper_id not in papers():
        raise HTTPException(status_code=404, detail=f"unknown paper_id {q.paper_id}")

    try:
        from agent import run_agent
    except ModuleNotFoundError as error:
        if error.name != "agent":
            raise
        raise HTTPException(status_code=503, detail="The NexGen agent is unavailable.") from error

    started = perf_counter()
    result = run_agent(q.paper_id, q.question)
    return {**result, "seconds": round(perf_counter() - started, 2)}

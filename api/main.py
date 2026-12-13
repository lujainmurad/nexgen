"""NexGen web server: the paper library, PDF upload, and evidence-grounded answers, plus the web app.

    uvicorn api.main:app --host 0.0.0.0 --port 8000        # then open http://localhost:8000

Settings (environment variables, all optional except the key):
    GEMINI_API_KEY        the LLM key (never in code)
    APP_PASSWORD          if set, every API call needs it (header X-App-Password)
    NEXGEN_RATE           questions per visitor per hour (default 30)
    NEXGEN_DAILY_LIMIT    questions per day for the whole site, a spending cap (default 400)
    NEXGEN_MAX_MB         largest PDF accepted (default 25)
    NEXGEN_AGENT          2 (default here: the v2.2 agent, test Answer F1 57.87) or 1 (the frozen v1 agent)

GA5's original endpoints (/health, /papers, /ask) still work as before."""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)                                             # config.py paths are relative to the repo
os.environ.setdefault("NEXGEN_AGENT", "2")                 # the web app serves the best agent; run_test keeps v1 as default

PASSWORD = os.environ.get("APP_PASSWORD", "")
RATE = int(os.environ.get("NEXGEN_RATE", "30"))
DAILY = int(os.environ.get("NEXGEN_DAILY_LIMIT", "400"))
MAX_MB = int(os.environ.get("NEXGEN_MAX_MB", "25"))

app = FastAPI(title="NexGen: evidence-grounded answers from research papers")


# ---------------------------------------------------------------- start-up: load the models once, in the background
_ready = threading.Event()
_error: list[str] = []


def _warm_up():
    try:
        import torch  # noqa: F401  (torch before faiss: the other order crashes on some machines)
        import run_test
        run_test.lock_models()                             # the CPU models are shared between request threads
        import agent, papers, retrieval, rerank, verify
        papers.store().qasper()
        retrieval.hybrid()
        rerank.load()
        verify._load_model()
        agent.get_agent()
    except Exception as e:                                  # reported by /api/health, not hidden
        _error.append(f"{type(e).__name__}: {e}")
    finally:
        _ready.set()


@app.on_event("startup")
def _start():
    threading.Thread(target=_warm_up, daemon=True).start()


def ready():
    if not _ready.wait(timeout=600):
        raise HTTPException(503, "The models are still loading. Try again in a minute.")
    if _error:
        raise HTTPException(503, f"The server could not start the models: {_error[0]}")


# ---------------------------------------------------------------- access: optional password, rate limits, spending cap
def check_password(request: Request):
    if PASSWORD and request.headers.get("x-app-password") != PASSWORD:
        raise HTTPException(401, "Password required.")


_hits: dict[str, deque] = defaultdict(deque)
_day = {"date": date.today(), "count": 0}
_limit_lock = threading.Lock()


def limit(request: Request, cost: int = 1, per_hour: int | None = None):
    who = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0].strip()
    now = time.time()
    with _limit_lock:
        q = _hits[who]
        while q and now - q[0] > 3600:
            q.popleft()
        if len(q) >= (per_hour or RATE):
            raise HTTPException(429, "Too many questions from this address. Try again later.")
        if _day["date"] != date.today():
            _day.update(date=date.today(), count=0)
        if _day["count"] + cost > DAILY:
            raise HTTPException(429, "The site reached its daily question limit. Try again tomorrow.")
        q.append(now)
        _day["count"] += cost


# ---------------------------------------------------------------- the library
@app.get("/api/health")
def api_health():
    import papers
    return {"status": "error" if _error else "ok" if _ready.is_set() else "loading", "error": _error[:1],
            "papers": len(papers.store().all()) if _ready.is_set() and not _error else None,
            "questions_today": _day["count"], "daily_limit": DAILY, "password": bool(PASSWORD)}


@app.get("/api/papers", dependencies=[Depends(check_password)])
def api_papers(q: str = "", limit_: Annotated[int, Query(alias="limit", ge=1, le=200)] = 60):
    ready()
    import papers
    return papers.store().list(q, limit_)


@app.get("/api/papers/{paper_id}", dependencies=[Depends(check_password)])
def api_paper(paper_id: str):
    ready()
    import papers
    p = papers.store().get(paper_id)
    if not p:
        raise HTTPException(404, "No paper with this id.")
    return {**papers.PaperStore.summary(p), "abstract": p.get("abstract", ""), "paragraphs": p["paragraphs"],
            "has_pdf": (papers.UPLOADS / f"{paper_id}.pdf").exists()}


@app.get("/api/papers/{paper_id}/pdf", dependencies=[Depends(check_password)])
def api_pdf(paper_id: str):
    import papers
    path = papers.UPLOADS / f"{Path(paper_id).name}.pdf"
    if not path.exists():
        raise HTTPException(404, "No PDF for this paper.")
    return FileResponse(path, media_type="application/pdf")


@app.post("/api/upload", dependencies=[Depends(check_password)])
async def api_upload(request: Request, file: UploadFile = File(...)):
    ready()
    limit(request, cost=0, per_hour=10)
    data = await file.read(MAX_MB * 1024 * 1024 + 1)
    if len(data) > MAX_MB * 1024 * 1024:
        raise HTTPException(413, f"The PDF is larger than {MAX_MB} MB.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(415, "This file is not a PDF.")
    import papers
    try:
        p = papers.store().add_pdf(data, file.filename or "")
    except ValueError as e:
        raise HTTPException(422, str(e))
    return papers.PaperStore.summary(p)


# ---------------------------------------------------------------- questions
class Question(BaseModel):
    paper_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]


def _result(s: dict, seconds: float) -> dict:
    cited = [p for p in s.get("evidence", []) if p["para_id"] in s.get("cited_ids", [])]
    return {"answer": s.get("answer", "Unanswerable"), "abstained": bool(s.get("abstained", True)),
            "evidence": [{k: p.get(k) for k in ("para_id", "section", "text", "rerank_score")} for p in cited],
            "supported": s.get("supported"), "support_score": s.get("support_score"),
            "retries": s.get("retries", 0), "trace": s.get("trace", []), "seconds": round(seconds, 2)}


def _public_error(e: Exception) -> str:
    """What a visitor sees when answering fails; the full error goes to the server log for the owner."""
    logging.getLogger("nexgen").exception("answering failed")
    status = getattr(e, "status_code", None)
    if status in (401, 403):
        return "The language model refused the request: the server's API key or its billing needs attention."
    if status == 429:
        return "The language model is busy right now (rate limit). Please try again in a minute."
    return "Something went wrong while answering. Please try again."


def _check(q: Question, request: Request):
    ready()
    import papers
    if not papers.store().get(q.paper_id):
        raise HTTPException(404, f"unknown paper_id {q.paper_id}")
    limit(request)


@app.post("/api/ask", dependencies=[Depends(check_password)])
def api_ask(q: Question, request: Request):
    _check(q, request)
    import agent
    started = time.perf_counter()
    try:
        s = agent.get_agent().invoke({"paper_id": q.paper_id, "question": q.question})
    except Exception as e:
        raise HTTPException(502, _public_error(e))
    return _result(s, time.perf_counter() - started)


@app.post("/api/ask/stream", dependencies=[Depends(check_password)])
def api_ask_stream(q: Question, request: Request):
    """Server-sent events: one "step" event per agent step as it happens, then the "answer" event."""
    _check(q, request)
    import agent

    def events():
        started, last, shown = time.perf_counter(), {}, 0
        try:
            for state in agent.get_agent().stream({"paper_id": q.paper_id, "question": q.question}, stream_mode="values"):
                last = state
                for step in state.get("trace", [])[shown:]:
                    yield f"event: step\ndata: {json.dumps(step)}\n\n"
                shown = len(state.get("trace", []))
            yield f"event: answer\ndata: {json.dumps(_result(last, time.perf_counter() - started))}\n\n"
        except Exception as e:
            yield f"event: error\ndata: {json.dumps(_public_error(e))}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------- GA5's original endpoints, unchanged in shape
@app.get("/health")
def health():
    return api_health()


@app.get("/papers", dependencies=[Depends(check_password)])
def list_papers(split: str = "dev", limit_: Annotated[int, Query(alias="limit", ge=1)] = 500):
    ready()
    import papers
    return [{"paper_id": p["paper_id"], "title": p["title"], "split": p["source"].split()[-1]}
            for p in papers.store().all().values() if p["source"] == f"QASPER {split}"][:limit_]


@app.post("/ask", dependencies=[Depends(check_password)])
def ask(q: Question, request: Request):
    _check(q, request)
    import agent
    started = time.perf_counter()
    return {**agent.run_agent(q.paper_id, q.question), "seconds": round(time.perf_counter() - started, 2)}


# ---------------------------------------------------------------- the web app
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")

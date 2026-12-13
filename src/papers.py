"""The paper library: the QASPER dev and test papers plus any PDF a user uploads.

    store().list("summarization")       # search titles and abstracts (keyword + meaning)
    store().get(paper_id)               # title, abstract and numbered paragraphs, for the reader view
    store().add_pdf(data, "x.pdf")      # parse a PDF into sections and paragraphs, index it, keep it on disk

An uploaded paper gets its own small hybrid index (BM25 + dense), registered with retrieval.py, so the
agent answers questions about it exactly as it does for QASPER papers."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UPLOADS = ROOT / "data" / "uploads"
MAX_WORDS = 220                      # longer paragraphs are split, so each one stays a focused retrieval unit
STOP_SECTIONS = re.compile(r"^(\d+\.?\s*)?(references|bibliography|acknowledge?ments?)\b", re.I)
HEADING_NUM = re.compile(r"^(\d+(\.\d+)*\.?|[A-Z]\.|[IVX]+\.)\s+[A-Z]")


# ---------------------------------------------------------------- PDF -> title, abstract, paragraphs
def _blocks(page) -> list[dict]:
    """Text blocks of one page in reading order, with their main font size and boldness. A block is cut where
    the font changes, so a heading that shares a block with its first paragraph becomes its own block.
    Two-column pages are read left column first, then right; full-width blocks (title, abstract, wide
    figures) split the page into bands that are read top to bottom."""
    width, height = page.rect.width, page.rect.height
    out = []

    def emit(lines, bbox):
        spans = [s for line in lines for s in line["spans"] if s["text"].strip()]
        text = ""
        for line in (" ".join(s["text"] for s in l["spans"]).strip() for l in lines):
            if line:
                text = text[:-1] + line if text.endswith("-") and line[:1].islower() else (text + " " + line).strip()
        x0, y0, x1, y1 = bbox
        if not spans or (y1 < height * 0.06 or y0 > height * 0.94) and len(text) < 80:   # running header, page number
            return
        sizes = Counter()
        for sp in spans:
            sizes[round(sp["size"], 1)] += len(sp["text"])
        bold = sum(len(sp["text"]) for sp in spans if sp["flags"] & 16 or "Bold" in sp["font"]) > 0.6 * sum(sizes.values())
        out.append({"text": re.sub(r"\s+", " ", text).strip(), "size": sizes.most_common(1)[0][0], "bold": bold,
                    "x0": x0, "y0": y0, "x1": x1, "wide": x0 < width * 0.4 and x1 > width * 0.6})

    def style(line):
        spans = [sp for sp in line["spans"] if sp["text"].strip()]
        if not spans:
            return None
        n = sum(len(sp["text"]) for sp in spans)
        bold = sum(len(sp["text"]) for sp in spans if sp["flags"] & 16 or "Bold" in sp["font"]) > 0.6 * n
        return (round(max(spans, key=lambda sp: len(sp["text"]))["size"]), bold)

    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        group, last = [], None
        for line in b["lines"]:
            st = style(line)
            if st is None:
                continue
            if group and st != last:
                emit(group, (min(l["bbox"][0] for l in group), group[0]["bbox"][1],
                             max(l["bbox"][2] for l in group), group[-1]["bbox"][3]))
                group = []
            group.append(line); last = st
        if group:
            emit(group, (min(l["bbox"][0] for l in group), group[0]["bbox"][1],
                         max(l["bbox"][2] for l in group), group[-1]["bbox"][3]))
    mid = width / 2
    ordered, band = [], []
    def flush():
        ordered.extend(sorted([b for b in band if b["x0"] < mid], key=lambda b: b["y0"]) +
                       sorted([b for b in band if b["x0"] >= mid], key=lambda b: b["y0"]))
        band.clear()
    for b in sorted(out, key=lambda b: b["y0"]):
        if b["wide"]:
            flush(); ordered.append(b)
        else:
            band.append(b)
    flush()
    return ordered


def _heading_text(t: str) -> str:
    """'2.1 Related Work' -> 'Related Work'; IEEE small caps 'R ELATED W ORK' -> 'Related Work'."""
    t = re.sub(r"\b([A-Z]) (?=[A-Z]{2,}\b)", r"\1", t)
    t = re.sub(r"^(\d+(\.\d+)*\.?|[A-Z]\.|[IVX]+\.)\s+", "", t).strip() or t
    return t.title() if t.isupper() and len(t) > 3 else t


def parse_pdf(data: bytes) -> dict:
    import pymupdf as fitz                                  # PyMuPDF

    doc = fitz.open(stream=data, filetype="pdf")
    pages = [_blocks(page) for page in doc]
    blocks = [b for page in pages for b in page]
    if not blocks:
        raise ValueError("No text found in this PDF (it may be a scanned image).")
    body = Counter()
    for b in blocks:
        body[b["size"]] += len(b["text"])
    body_size = body.most_common(1)[0][0]
    top = pages[0][:10]                                     # the title: the largest text near the top of page 1,
    first = max(range(len(top)), key=lambda i: (top[i]["size"], -top[i]["y0"]))   # with the lines that follow it
    title_blocks = [top[first]]                             # in the same size
    for b in top[first + 1:]:
        if abs(b["size"] - top[first]["size"]) > 0.5:
            break
        title_blocks.append(b)
    title = (doc.metadata or {}).get("title") or ""
    if len(title) < 8 or title.lower().startswith(("microsoft", "untitled", "arxiv")):
        title = " ".join(b["text"] for b in title_blocks)
    skip = {id(b) for b in title_blocks}

    def is_heading(b) -> bool:
        words = b["text"].split()
        if not words or len(words) > 14 or b["text"].endswith((".", ",", ";")) and not HEADING_NUM.match(b["text"]):
            return False
        caps = b["text"].replace(" ", "").isupper() and len(words) <= 12             # IEEE small caps
        return bool(HEADING_NUM.match(b["text"])) or b["size"] >= body_size + 0.8 or (b["bold"] and len(words) <= 8) or caps

    section, paragraphs, front, abstract, stop = "Introduction", [], [], "", False
    started = False                                         # the authors and affiliations come before this
    for b in blocks:
        if id(b) in skip:
            continue
        t = b["text"]
        if re.match(r"^abstract\b", t, re.I) and len(t) < 20:
            section, started = "Abstract", True
            continue
        if is_heading(b):
            name = _heading_text(t)
            if STOP_SECTIONS.match(name):
                stop = True
            elif stop and HEADING_NUM.match(t) is None and not name.lower().startswith("appendix"):
                continue
            else:
                stop = False
            section, started = name, True
            continue
        if stop or len(t) < 40:
            continue
        if re.match(r"^abstract[\s.:\u2014-]+", t, re.I):
            section, started, t = "Abstract", True, re.sub(r"^abstract[\s.:\u2014-]+", "", t, flags=re.I)
        if not started:
            front.append({"section": "Front matter", "text": t})
            continue
        prev = paragraphs[-1] if paragraphs else None
        if prev and prev["section"] == section and not prev["text"].endswith((".", ":", "?", "!")) and t[:1].islower():
            prev["text"] = f"{prev['text']} {t}"           # a paragraph broken by a column or a page
        else:
            paragraphs.append({"section": section, "text": t})
        if section == "Abstract" and not abstract:
            abstract = t
    paragraphs = paragraphs or front
    chunks = []
    for p in paragraphs:
        words = p["text"].split()
        for i in range(0, len(words), MAX_WORDS):
            chunks.append({"section": p["section"], "text": " ".join(words[i:i + MAX_WORDS])})
    if not abstract and chunks:
        abstract = chunks[0]["text"]
    return {"title": re.sub(r"\s+", " ", title).strip()[:300], "abstract": abstract[:2000], "paragraphs": chunks,
            "pages": len(doc)}


# ---------------------------------------------------------------- the library
class PaperStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._qasper = None
        self._uploads: dict[str, dict] = {}
        self._vecs = None                                    # title + abstract embeddings, for search
        UPLOADS.mkdir(parents=True, exist_ok=True)
        for f in sorted(UPLOADS.glob("*.json")):
            paper = json.loads(f.read_text(encoding="utf-8"))
            self._uploads[paper["paper_id"]] = paper

    def qasper(self) -> dict:
        if self._qasper is None:
            from data import load_tables
            papers = {}
            for split in ("dev", "test"):
                raw = json.load(open(ROOT / "data" / "raw" / f"qasper-{split}-v0.3.json", encoding="utf-8"))
                paras = load_tables(split)[0]
                for pid, g in paras.groupby("paper_id", sort=False):
                    papers[pid] = {"paper_id": pid, "title": raw[pid]["title"], "abstract": raw[pid].get("abstract", ""),
                                   "source": f"QASPER {split}", "paragraphs": g[["para_id", "section", "text"]].to_dict("records")}
            self._qasper = papers
        return self._qasper

    def all(self) -> dict:
        return {**self._uploads, **self.qasper()}

    def get(self, paper_id: str) -> dict | None:
        paper = self._uploads.get(paper_id) or self.qasper().get(paper_id)
        if paper and paper_id in self._uploads:
            self._register(paper)
        return paper

    @staticmethod
    def summary(p: dict) -> dict:
        return {"paper_id": p["paper_id"], "title": p["title"], "abstract": p.get("abstract", "")[:400],
                "source": p["source"], "paragraphs": len(p["paragraphs"])}

    def list(self, query: str = "", limit: int = 50) -> list[dict]:
        papers = list(self.all().values())
        if not query.strip():
            return [self.summary(p) for p in papers[:limit]]
        q = query.lower()
        keyword = [p for p in papers if q in p["title"].lower()]
        seen = {p["paper_id"] for p in keyword}
        return [self.summary(p) for p in (keyword + [p for p in self.search(query, limit) if p["paper_id"] not in seen])[:limit]]

    def search(self, query: str, k: int = 10) -> list[dict]:
        """Semantic search over titles and abstracts (the paper-search index, AA3), with the dense model."""
        import retrieval
        papers = list(self.all().values())
        model = retrieval.hybrid().dense.model
        with retrieval.LOCK:
            if self._vecs is None or len(self._vecs[0]) != len(papers):
                texts = [f"{p['title']}. {p.get('abstract', '')}" for p in papers]
                self._vecs = ([p["paper_id"] for p in papers],
                              model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False))
            ids, vecs = self._vecs
            q = model.encode([query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0]
        order = np.argsort(-(vecs @ q))[:k]
        by_id = self.all()
        return [{**by_id[ids[i]], "score": float((vecs @ q)[i])} for i in order]

    def add_pdf(self, data: bytes, filename: str = "") -> dict:
        paper_id = "upload-" + hashlib.sha1(data).hexdigest()[:12]
        if paper_id in self._uploads:
            return self._uploads[paper_id]
        parsed = parse_pdf(data)
        if len(parsed["paragraphs"]) < 3:
            raise ValueError("Too little text could be read from this PDF.")
        paper = {"paper_id": paper_id, "title": parsed["title"] or filename, "abstract": parsed["abstract"],
                 "source": "uploaded", "filename": filename, "pages": parsed["pages"],
                 "paragraphs": [{"para_id": f"{paper_id}_{i}", **p} for i, p in enumerate(parsed["paragraphs"])]}
        (UPLOADS / f"{paper_id}.pdf").write_bytes(data)
        (UPLOADS / f"{paper_id}.json").write_text(json.dumps(paper), encoding="utf-8")
        with self._lock:
            self._uploads[paper_id] = paper
            self._vecs = None
        self._register(paper)
        return paper

    @staticmethod
    def _register(paper: dict) -> None:
        import retrieval
        if paper["paper_id"] not in retrieval.EXTRA:
            retrieval.add_paper(paper["paper_id"], pd.DataFrame(paper["paragraphs"]).assign(paper_id=paper["paper_id"]))


_STORE = None


def store() -> PaperStore:
    global _STORE
    if _STORE is None:
        _STORE = PaperStore()
    return _STORE

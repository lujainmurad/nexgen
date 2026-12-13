from __future__ import annotations
import re
from collections import defaultdict
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKEN = re.compile(r"[a-z0-9]+")

def tokenize(text):
    return [w for w in TOKEN.findall(text.lower()) if w not in ENGLISH_STOP_WORDS]

def bm25_tokenizer(stem: bool = False):
    """The plain tokenizer, or one that also applies the Porter stemmer (TQ1 compares both)."""
    if not stem:
        return tokenize
    from functools import lru_cache
    from nltk.stem import PorterStemmer
    stem_word = lru_cache(maxsize=None)(PorterStemmer().stem)   # stems each distinct word once, then reuses it

    def stem_tokenize(text: str) -> list[str]:
        return [stem_word(w) for w in tokenize(text)]
    return stem_tokenize

class BM25Retriever:
    def __init__(self, paragraphs: pd.DataFrame, k1: float = 1.5, b: float = 0.75, tokenizer=tokenize):
        self.tokenizer = tokenizer
        self.by_paper = {}
        for pid, g in paragraphs.groupby("paper_id", sort=False):
            g = g.drop_duplicates("text")
            docs = [tokenizer(t) for t in g["text"]]
            self.by_paper[pid] = (g["para_id"].tolist(), BM25Okapi(docs, k1=k1, b=b))

    def rank(self, paper_id: str, question: str) -> list[tuple[str, float]]:
        ids, bm25 = self.by_paper[paper_id]
        scores = bm25.get_scores(self.tokenizer(question))
        order = np.argsort(-scores, kind="stable")
        return [(ids[i], float(scores[i])) for i in order]

class DenseRetriever:
    """Embeds every paragraph once into one FAISS index, then searches only the asked paper
    with an ID selector."""
    def __init__(self, paragraphs, model=None, model_name="sentence-transformers/all-MiniLM-L6-v2",
                 query_prefix="", passage_prefix="", batch_size=64):
        import faiss
        from sentence_transformers import SentenceTransformer
        self.faiss = faiss
        self.model = model if model is not None else SentenceTransformer(model_name)
        self.query_prefix = query_prefix
        self.paras = paragraphs.drop_duplicates(["paper_id", "text"]).reset_index(drop=True)
        vecs = self.model.encode([passage_prefix + t for t in self.paras["text"].tolist()], batch_size=batch_size,
                                 normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
        vecs = np.ascontiguousarray(vecs, dtype="float32")
        self.index = faiss.IndexFlatIP(vecs.shape[1])   # inner product = cosine on normalised vectors
        self.index.add(vecs)
        self.rows_by_paper = {pid: np.asarray(rows, dtype="int64")
                              for pid, rows in self.paras.groupby("paper_id", sort=False).indices.items()}
        self.para_ids = self.paras["para_id"].tolist()

    def encode_questions(self, questions):
        q = self.model.encode([self.query_prefix + x for x in questions], normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
        return np.ascontiguousarray(q, dtype="float32")

    def rank(self, paper_id, question=None, q_vec=None):
        rows = self.rows_by_paper[paper_id]
        if q_vec is None:
            q_vec = self.encode_questions([question])
        params = self.faiss.SearchParameters(sel=self.faiss.IDSelectorBatch(rows))
        scores, hits = self.index.search(q_vec.reshape(1, -1), len(rows), params=params)
        return [(self.para_ids[i], float(s)) for s, i in zip(scores[0], hits[0]) if i != -1]

    def save(self, path_prefix):
        self.faiss.write_index(self.index, path_prefix + ".faiss")
        self.paras[["paper_id", "para_id"]].to_parquet(path_prefix + "_ids.parquet", index=False)

    @classmethod
    def load(cls, path_prefix: str, model=None, model_name: str = "", query_prefix: str = ""):
        """Reopen a saved index, so the paragraphs are not embedded again (AA4, API, test run)."""
        import faiss
        from sentence_transformers import SentenceTransformer

        self = cls.__new__(cls)
        self.faiss, self.query_prefix = faiss, query_prefix
        self.model = model if model is not None else SentenceTransformer(model_name)
        self.index = faiss.read_index(path_prefix + ".faiss")
        self.paras = pd.read_parquet(path_prefix + "_ids.parquet")
        self.rows_by_paper = {pid: np.asarray(rows, dtype="int64")
                              for pid, rows in self.paras.groupby("paper_id", sort=False).indices.items()}
        self.para_ids = self.paras["para_id"].tolist()
        return self

def rrf(rankings: list[list[tuple[str, float]]], k: int = 60, weights=None) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion (Cormack et al., 2009): score = sum over rankers of w / (k + rank).
    weights=None gives every ranker weight 1, the original method; TQ1 tries others."""
    fused = defaultdict(float)
    for ranking, w in zip(rankings, weights or [1.0] * len(rankings)):
        for rank, (pid, _) in enumerate(ranking, start=1):
            fused[pid] += w / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)

class HybridRetriever:
    """BM25 + dense fused with RRF. Returns Passage dicts, the shape every other module expects."""

    def __init__(self, paragraphs: pd.DataFrame, dense: DenseRetriever, k1: float = 1.5, b: float = 0.75,
                 stem: bool = False, rrf_k: int = 60, weights=None):
        self.bm25 = BM25Retriever(paragraphs, k1=k1, b=b, tokenizer=bm25_tokenizer(stem))
        self.dense, self.rrf_k, self.weights = dense, rrf_k, weights
        p = paragraphs.drop_duplicates("para_id")
        self.text, self.section = dict(zip(p.para_id, p.text)), dict(zip(p.para_id, p.section))

    def __call__(self, paper_id: str, query: str, k: int = 20) -> list[dict]:
        fused = rrf([self.bm25.rank(paper_id, query), self.dense.rank(paper_id, query)], self.rrf_k, self.weights)
        return [{"para_id": pid, "text": self.text[pid], "section": self.section[pid], "score": round(s, 6)}
                for pid, s in fused[:k]]

_HYBRID = None

def hybrid() -> HybridRetriever:
    """The shared retriever behind retrieve(): best settings from config.py, over the dev and test
    papers. The dense index is built once, saved, and reopened on later runs."""
    global _HYBRID
    import os

    import config
    from data import load_tables

    if _HYBRID is None:
        paras = pd.concat([load_tables(s)[0] for s in ("dev", "test")], ignore_index=True)
        prefix = config.DENSE_INDEX
        if os.path.exists(prefix + ".faiss"):
            dense = DenseRetriever.load(prefix, model_name=config.DENSE_MODEL, query_prefix=config.QUERY_PREFIX)
        else:
            dense = DenseRetriever(paras, model_name=config.DENSE_MODEL, query_prefix=config.QUERY_PREFIX,
                                   passage_prefix=config.PASSAGE_PREFIX)
            dense.save(prefix)
        _HYBRID = HybridRetriever(paras, dense, config.BM25_K1, config.BM25_B, config.BM25_STEM, config.RRF_K,
                                  config.RRF_WEIGHTS)
    return _HYBRID

EXTRA: dict[str, HybridRetriever] = {}       # uploaded papers: one small hybrid index each
import threading
LOCK = threading.RLock()                     # the web server's threads share the CPU models through this lock


def add_paper(paper_id: str, paragraphs: pd.DataFrame) -> None:
    """Index one more paper (an uploaded PDF) with the same settings and the same dense model."""
    import config
    with LOCK:
        dense = DenseRetriever(paragraphs, model=hybrid().dense.model, query_prefix=config.QUERY_PREFIX,
                               passage_prefix=config.PASSAGE_PREFIX)
    EXTRA[paper_id] = HybridRetriever(paragraphs, dense, config.BM25_K1, config.BM25_B, config.BM25_STEM,
                                      config.RRF_K, config.RRF_WEIGHTS)


def paper_paragraphs(paper_id: str) -> list[dict]:
    """Every paragraph of one paper in reading order (figure and table captions last): the agent reads the
    whole paper once before it says the paper does not answer a question."""
    h = EXTRA.get(paper_id) or hybrid()
    return [{"para_id": pid, "text": h.text[pid], "section": h.section[pid]} for pid in h.bm25.by_paper[paper_id][0]]


def retrieve(paper_id: str, query: str, k: int | None = None) -> list[dict]:
    """The final retrieve() (AA4). Same inputs and outputs as the stub."""
    import config
    return (EXTRA.get(paper_id) or hybrid())(paper_id, query, k or config.RETRIEVE_K)

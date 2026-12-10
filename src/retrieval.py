
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.stem import PorterStemmer


TOKEN = re.compile(r"[a-z0-9]+")
STEMMER = PorterStemmer()


def tokenize(text, stemming=True):
    tokens = [
        w for w in TOKEN.findall(text.lower())
        if w not in ENGLISH_STOP_WORDS
    ]

    if stemming:
        tokens = [STEMMER.stem(w) for w in tokens]

    return tokens


class BM25Retriever:
    def __init__(self, paragraphs, k1=2.0, b=0.5, stemming=True):
        self.by_paper = {}

        for pid, g in paragraphs.groupby("paper_id", sort=False):
            g = g.drop_duplicates("text")

            self.by_paper[pid] = (
                g["para_id"].tolist(),
                BM25Okapi(
                    [tokenize(t, stemming) for t in g["text"]],
                    k1=k1,
                    b=b
                )
            )

    def rank(self, paper_id, question):
        ids, bm25 = self.by_paper[paper_id]

        scores = bm25.get_scores(tokenize(question))

        return [
            (ids[i], float(scores[i]))
            for i in np.argsort(-scores, kind="stable")
        ]


class DenseRetriever:
    """Embeds every paragraph once into one FAISS index, then searches only the asked paper
    with an ID selector."""

    def __init__(
        self,
        paragraphs,
        model=None,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        query_prefix="",
        passage_prefix="",
        batch_size=64
    ):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.faiss = faiss
        self.model = (
            model if model is not None
            else SentenceTransformer(model_name)
        )

        self.query_prefix = query_prefix

        self.paras = (
            paragraphs
            .drop_duplicates(["paper_id", "text"])
            .reset_index(drop=True)
        )

        vecs = self.model.encode(
            [passage_prefix + t for t in self.paras["text"].tolist()],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        vecs = np.ascontiguousarray(vecs, dtype="float32")

        self.index = self.faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

        self.rows_by_paper = {
            pid: np.asarray(rows, dtype="int64")
            for pid, rows in self.paras.groupby(
                "paper_id", sort=False
            ).indices.items()
        }

        self.para_ids = self.paras["para_id"].tolist()

    def encode_questions(self, questions):
        q = self.model.encode(
            [self.query_prefix + x for x in questions],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        return np.ascontiguousarray(q, dtype="float32")

    def rank(self, paper_id, question=None, q_vec=None):
        rows = self.rows_by_paper[paper_id]

        if q_vec is None:
            q_vec = self.encode_questions([question])

        params = self.faiss.SearchParameters(
            sel=self.faiss.IDSelectorBatch(rows)
        )

        scores, hits = self.index.search(
            q_vec.reshape(1, -1),
            len(rows),
            params=params
        )

        return [
            (self.para_ids[i], float(s))
            for s, i in zip(scores[0], hits[0])
            if i != -1
        ]

    def save(self, path_prefix):
        self.faiss.write_index(
            self.index,
            path_prefix + ".faiss"
        )

        self.paras[["paper_id", "para_id"]].to_parquet(
            path_prefix + "_ids.parquet",
            index=False
        )


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion: each ranker adds 1 / (k + rank) to a paragraph's score."""

    fused = defaultdict(float)

    for ranking in rankings:
        for rank, (pid, _) in enumerate(ranking, start=1):
            fused[pid] += 1.0 / (k + rank)

    return sorted(
        fused.items(),
        key=lambda x: x[1],
        reverse=True
    )

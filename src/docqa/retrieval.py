"""Retrievers: BM25 (lexical), TF-IDF on character n-grams, and a hybrid of both.

Character n-grams make the TF-IDF retriever robust to French/English morphology and
typos ("remboursé" / "remboursement"); BM25 rewards exact keyword matches. The hybrid
combines both rankings with Reciprocal Rank Fusion (Cormack et al., 2009).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .ingest import Chunk
from .text import normalize, tokenize


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [tokenize(c.text) for c in chunks]
        self.lengths = np.array([len(d) for d in self.docs], dtype=float)
        self.avg_length = float(self.lengths.mean()) if len(self.docs) else 0.0
        self.term_freqs = [Counter(d) for d in self.docs]
        document_freq: Counter[str] = Counter()
        for doc in self.docs:
            document_freq.update(set(doc))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in document_freq.items()}

    def scores(self, query: str) -> np.ndarray:
        terms = tokenize(query)
        result = np.zeros(len(self.chunks))
        for i, tf in enumerate(self.term_freqs):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avg_length or 1))
            for term in terms:
                freq = tf.get(term, 0)
                if freq:
                    result[i] += self.idf.get(term, 0.0) * freq * (self.k1 + 1) / (freq + norm)
        return result

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return _top_k(self.chunks, self.scores(query), k)


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), preprocessor=normalize, sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def scores(self, query: str) -> np.ndarray:
        return cosine_similarity(self.vectorizer.transform([query]), self.matrix).ravel()

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return _top_k(self.chunks, self.scores(query), k)


class HybridRetriever:
    name = "hybrid"

    def __init__(self, chunks: list[Chunk], rrf_k: int = 60) -> None:
        self.chunks = chunks
        self.bm25 = BM25Retriever(chunks)
        self.tfidf = TfidfRetriever(chunks)
        self.rrf_k = rrf_k

    def scores(self, query: str) -> np.ndarray:
        fused = np.zeros(len(self.chunks))
        for scores in (self.bm25.scores(query), self.tfidf.scores(query)):
            ranks = np.argsort(-scores, kind="stable")
            for position, index in enumerate(ranks):
                fused[index] += 1.0 / (self.rrf_k + position + 1)
        return fused

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return _top_k(self.chunks, self.scores(query), k)


RETRIEVERS = {"bm25": BM25Retriever, "tfidf": TfidfRetriever, "hybrid": HybridRetriever}


def build_retriever(name: str, chunks: list[Chunk]):
    try:
        return RETRIEVERS[name](chunks)
    except KeyError as error:
        raise ValueError(f"Unknown retriever '{name}'. Choose from {sorted(RETRIEVERS)}") from error


def _top_k(chunks: list[Chunk], scores: np.ndarray, k: int) -> list[Hit]:
    order = np.argsort(-scores, kind="stable")[:k]
    return [Hit(chunks[i], float(scores[i]), rank) for rank, i in enumerate(order, start=1)]

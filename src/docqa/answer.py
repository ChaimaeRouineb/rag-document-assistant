"""Answering: retrieve passages, decide whether the documents support an answer, then answer
with citations.

Two answer generators are available:

* ``extractive`` (default): returns the most relevant sentences verbatim with their source.
  It needs no model or API key, is fully reproducible and cannot invent facts.
* ``ollama`` (optional): sends the retrieved passages to a local LLM served by Ollama and asks
  for a cited answer. Not exercised by the test suite; see README.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import requests

from .ingest import Chunk
from .retrieval import Hit, build_retriever
from .text import detect_language, split_sentences, stems

REFUSALS = {
    "fr": "Je ne trouve pas cette information dans les documents fournis.",
    "en": "I could not find this information in the provided documents.",
}


@dataclass
class Citation:
    source: str
    section: str
    page: int | None
    chunk_id: str


@dataclass
class Answer:
    question: str
    language: str
    answered: bool
    answer: str
    coverage: float
    citations: list[Citation] = field(default_factory=list)
    passages: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "language": self.language,
            "answered": self.answered,
            "answer": self.answer,
            "coverage": round(self.coverage, 3),
            "citations": [c.__dict__ for c in self.citations],
            "passages": self.passages,
        }


def query_coverage(question: str, chunk: Chunk) -> float:
    """Share of the question's content words that appear in the chunk (0..1)."""
    terms = stems(question)
    if not terms:
        return 0.0
    return len(terms & stems(chunk.text)) / len(terms)


class ExtractiveGenerator:
    name = "extractive"

    def generate(self, question: str, hits: list[Hit], language: str) -> tuple[str, list[Chunk]]:
        terms = stems(question)
        candidates: list[tuple[float, int, str, Chunk]] = []
        for hit in hits:
            for order, sentence in enumerate(split_sentences(_body(hit.chunk))):
                overlap = len(terms & stems(sentence))
                if overlap:
                    # favour higher-ranked passages, then earlier sentences
                    score = overlap + 0.5 / hit.rank - 0.01 * order
                    candidates.append((score, order, sentence, hit.chunk))
        if not candidates:
            return "", []
        candidates.sort(key=lambda c: c[0], reverse=True)
        best_score = candidates[0][0]
        chosen = [c for c in candidates[:2] if c[0] >= 0.75 * best_score]
        text = " ".join(f"{sentence} [{chunk.chunk_id}]" for _, _, sentence, chunk in chosen)
        sources = list({c[3].chunk_id: c[3] for c in chosen}.values())
        return text, sources


class OllamaGenerator:
    name = "ollama"

    def __init__(self, model: str | None = None, host: str | None = None) -> None:
        self.model = model or os.getenv("DOCQA_OLLAMA_MODEL", "mistral")
        self.host = host or os.getenv("DOCQA_OLLAMA_HOST", "http://localhost:11434")

    def generate(self, question: str, hits: list[Hit], language: str) -> tuple[str, list[Chunk]]:
        context = "\n\n".join(f"[{h.chunk.chunk_id}] {h.chunk.text}" for h in hits)
        instruction = (
            "Réponds uniquement à partir des passages ci-dessous, en français, et cite les "
            "identifiants entre crochets. Si la réponse n'y figure pas, dis-le."
            if language == "fr"
            else "Answer only from the passages below, in English, citing the ids in brackets. "
            "If the answer is not there, say so."
        )
        prompt = f"{instruction}\n\nPassages:\n{context}\n\nQuestion: {question}\nAnswer:"
        response = requests.post(
            f"{self.host}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        cited = [h.chunk for h in hits if h.chunk.chunk_id in response.json().get("response", "")]
        return response.json().get("response", "").strip(), cited or [hits[0].chunk]


GENERATORS = {"extractive": ExtractiveGenerator, "ollama": OllamaGenerator}


class DocumentAssistant:
    def __init__(
        self,
        chunks: list[Chunk],
        retriever: str = "hybrid",
        generator: str = "extractive",
        top_k: int = 3,
        min_coverage: float = 0.4,
    ) -> None:
        if not chunks:
            raise ValueError("No document chunks to index.")
        self.chunks = chunks
        self.retriever = build_retriever(retriever, chunks)
        self.generator = GENERATORS[generator]()
        self.top_k = top_k
        self.min_coverage = min_coverage

    def ask(self, question: str) -> Answer:
        language = detect_language(question)
        hits = self.retriever.search(question, k=self.top_k)
        coverage = max((query_coverage(question, h.chunk) for h in hits), default=0.0)
        passages = [
            {"chunk_id": h.chunk.chunk_id, "rank": h.rank, "score": round(h.score, 4)} for h in hits
        ]
        if coverage < self.min_coverage:
            return Answer(question, language, False, REFUSALS[language], coverage, [], passages)
        text, used = self.generator.generate(question, hits, language)
        if not text:
            return Answer(question, language, False, REFUSALS[language], coverage, [], passages)
        citations = [Citation(c.source, c.section, c.page, c.chunk_id) for c in used]
        return Answer(question, language, True, text, coverage, citations, passages)


def _body(chunk: Chunk) -> str:
    """Chunk text without the prepended section title."""
    prefix = f"{chunk.section}. "
    return chunk.text[len(prefix):] if chunk.section and chunk.text.startswith(prefix) else chunk.text

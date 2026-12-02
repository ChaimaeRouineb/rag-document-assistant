"""Retrieval and refusal evaluation on a labelled question set.

Each line of the JSONL file is::

    {"id": "q01", "question": "...", "gold_source": "file.md", "gold_phrase": "14 jours"}

``gold_source``/``gold_phrase`` are null for questions the documents cannot answer.
A retrieved chunk is relevant when it comes from ``gold_source`` and contains ``gold_phrase``.
Labelling by phrase (not by chunk id) keeps the gold set valid if the chunking changes.

Metrics:
* Hit@k  - share of answerable questions with a relevant chunk in the top k.
* MRR@k  - mean reciprocal rank of the first relevant chunk.
* Answer support - share of answerable questions whose returned answer cites a relevant chunk.
* Refusal precision/recall - on the unanswerable questions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .answer import DocumentAssistant
from .ingest import Chunk
from .retrieval import build_retriever
from .text import normalize


@dataclass
class Question:
    id: str
    question: str
    gold_source: str | None
    gold_phrase: str | None

    @property
    def answerable(self) -> bool:
        return self.gold_source is not None


def load_questions(path: Path) -> list[Question]:
    with path.open(encoding="utf-8") as handle:
        return [Question(**json.loads(line)) for line in handle if line.strip()]


def is_relevant(chunk: Chunk, question: Question) -> bool:
    return (
        question.answerable
        and chunk.source == question.gold_source
        and normalize(question.gold_phrase or "") in normalize(chunk.text)
    )


def evaluate_retrieval(chunks: list[Chunk], questions: list[Question], name: str, k: int = 5) -> dict:
    retriever = build_retriever(name, chunks)
    answerable = [q for q in questions if q.answerable]
    hits_at = {1: 0, 3: 0, k: 0}
    reciprocal = 0.0
    for question in answerable:
        ranked = retriever.search(question.question, k=k)
        first = next((h.rank for h in ranked if is_relevant(h.chunk, question)), None)
        if first:
            reciprocal += 1 / first
            for cutoff in hits_at:
                hits_at[cutoff] += first <= cutoff
    n = len(answerable) or 1
    return {
        "retriever": name,
        "questions": len(answerable),
        **{f"hit@{c}": round(v / n, 3) for c, v in sorted(hits_at.items())},
        f"mrr@{k}": round(reciprocal / n, 3),
    }


def evaluate_assistant(chunks: list[Chunk], questions: list[Question], **kwargs) -> dict:
    assistant = DocumentAssistant(chunks, **kwargs)
    supported = refused_correct = refused_wrong = 0
    failures = []
    for question in questions:
        answer = assistant.ask(question.question)
        if question.answerable:
            cited = {c.chunk_id for c in answer.citations}
            ok = answer.answered and any(
                is_relevant(chunk, question) for chunk in chunks if chunk.chunk_id in cited
            )
            supported += ok
            refused_wrong += not answer.answered
            if not ok:
                failures.append({"id": question.id, "question": question.question, "answer": answer.answer})
        else:
            refused_correct += not answer.answered
            if answer.answered:
                failures.append({"id": question.id, "question": question.question, "answer": answer.answer})
    answerable = sum(q.answerable for q in questions)
    unanswerable = len(questions) - answerable
    total_refusals = refused_correct + refused_wrong
    return {
        "answerable": answerable,
        "unanswerable": unanswerable,
        "answer_support": round(supported / (answerable or 1), 3),
        "refusal_recall": round(refused_correct / (unanswerable or 1), 3),
        "refusal_precision": round(refused_correct / total_refusals, 3) if total_refusals else None,
        "failures": failures,
    }

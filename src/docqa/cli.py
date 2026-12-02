"""Command line: ask questions or run the evaluation.

    python -m docqa ask "Quel est le délai de retour ?"
    python -m docqa eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .answer import DocumentAssistant
from .evaluate import evaluate_assistant, evaluate_retrieval, load_questions
from .ingest import load_documents

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="docqa", description="Document Q&A with citations")
    parser.add_argument("--docs", type=Path, default=ROOT / "data" / "sample_docs")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="Ask one question")
    ask.add_argument("question")
    ask.add_argument("--retriever", default="hybrid", choices=["bm25", "tfidf", "hybrid"])
    evaluation = sub.add_parser("eval", help="Evaluate retrieval and refusals")
    evaluation.add_argument("--questions", type=Path, default=ROOT / "data" / "eval" / "questions.jsonl")
    evaluation.add_argument("--k", type=int, default=5)
    args = parser.parse_args(argv)

    chunks = load_documents(args.docs)
    if args.command == "ask":
        answer = DocumentAssistant(chunks, retriever=args.retriever).ask(args.question)
        print(json.dumps(answer.to_dict(), ensure_ascii=False, indent=2))
        return

    questions = load_questions(args.questions)
    retrieval = [evaluate_retrieval(chunks, questions, name, k=args.k) for name in ("bm25", "tfidf", "hybrid")]
    assistant = evaluate_assistant(chunks, questions, retriever="hybrid")
    print(json.dumps({"chunks": len(chunks), "retrieval": retrieval, "assistant": assistant},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

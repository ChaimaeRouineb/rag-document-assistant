"""Regression guard: fails if a change makes retrieval or answering noticeably worse."""

from docqa.evaluate import evaluate_assistant, evaluate_retrieval, load_questions


def test_eval_set_shape(root):
    questions = load_questions(root / "data" / "eval" / "questions.jsonl")
    assert sum(q.answerable for q in questions) == 32
    assert sum(not q.answerable for q in questions) == 8


def test_hybrid_retrieval_quality(root, chunks):
    questions = load_questions(root / "data" / "eval" / "questions.jsonl")
    result = evaluate_retrieval(chunks, questions, "hybrid", k=5)
    assert result["hit@5"] >= 0.95
    assert result["hit@3"] >= 0.9


def test_answer_quality(root, chunks):
    questions = load_questions(root / "data" / "eval" / "questions.jsonl")
    result = evaluate_assistant(chunks, questions)
    assert result["answer_support"] >= 0.8
    assert result["refusal_recall"] >= 0.7

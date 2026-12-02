import pytest

from docqa.answer import DocumentAssistant


@pytest.fixture(scope="module")
def assistant(chunks):
    return DocumentAssistant(chunks)


def test_answer_cites_its_source(assistant):
    answer = assistant.ask("Quelle est la durée de la garantie sur un produit défectueux ?")
    assert answer.answered
    assert "12 mois" in answer.answer
    assert answer.citations[0].source == "politique_retours_fr.md"
    assert f"[{answer.citations[0].chunk_id}]" in answer.answer


def test_refuses_when_documents_do_not_cover_question(assistant):
    answer = assistant.ask("Who is the CEO of Atlas Logistique?")
    assert not answer.answered
    assert answer.citations == []
    assert answer.answer.startswith("I could not find")


def test_refusal_is_in_question_language(assistant):
    answer = assistant.ask("Quel est le salaire d'un préparateur de commandes ?")
    assert not answer.answered
    assert answer.language == "fr"
    assert answer.answer.startswith("Je ne trouve pas")


def test_empty_index_is_rejected():
    with pytest.raises(ValueError):
        DocumentAssistant([])

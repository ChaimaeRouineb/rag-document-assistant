import pytest

from docqa.retrieval import build_retriever


@pytest.mark.parametrize("name", ["bm25", "tfidf", "hybrid"])
@pytest.mark.parametrize(
    "question, source",
    [
        ("Combien coûte la livraison standard ?", "livraison_fr.md"),
        ("How often do passwords expire?", "it_security_policy_en.md"),
        ("Combien de jours de congé payé par an ?", "conges_rh_fr.md"),
    ],
)
def test_top_hit_comes_from_expected_document(chunks, name, question, source):
    hits = build_retriever(name, chunks).search(question, k=3)
    assert hits[0].chunk.source == source
    assert [h.rank for h in hits] == [1, 2, 3]


def test_unknown_retriever(chunks):
    with pytest.raises(ValueError):
        build_retriever("nope", chunks)

from docqa.text import detect_language, normalize, split_sentences, stems, tokenize


def test_normalize_removes_accents_and_case():
    assert normalize("Délai Égal") == "delai egal"


def test_tokenize_drops_stopwords_and_plural():
    assert tokenize("Les produits sont retournés") == ["produit", "retourne"]


def test_stems_match_word_variants():
    assert stems("remboursé") & stems("remboursement")


def test_detect_language():
    assert detect_language("Quel est le délai de retour ?") == "fr"
    assert detect_language("How long must a password be?") == "en"


def test_split_sentences():
    assert split_sentences("Un. Deux ! Trois ?") == ["Un.", "Deux !", "Trois ?"]

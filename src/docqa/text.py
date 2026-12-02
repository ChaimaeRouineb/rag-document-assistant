"""Text normalisation, tokenisation and language detection for French and English."""

from __future__ import annotations

import re
import unicodedata

_STOPWORDS_FR = {
    "a", "au", "aux", "avec", "ce", "ces", "cette", "dans", "de", "des", "du", "elle", "en", "est",
    "et", "il", "ils", "je", "la", "le", "les", "leur", "lui", "ma", "mais", "me", "mes", "moi",
    "mon", "ne", "nos", "notre", "nous", "on", "ou", "par", "pas", "pour", "qu", "que", "qui",
    "sa", "se", "ses", "son", "sont", "sur", "ta", "te", "tes", "toi", "ton", "tu", "un", "une",
    "vos", "votre", "vous", "y", "d", "l", "s", "n", "c", "j", "m", "t", "quel", "quelle",
    "quels", "quelles", "combien", "comment", "quand", "est-ce", "faut", "peut", "peuvent",
    "dois", "doit", "il", "y", "a-t-il", "apres", "avant", "entre", "plus", "moins", "tout",
    "tous", "toute", "toutes", "si", "etre", "avoir", "fait", "ont", "sont",
}
_STOPWORDS_EN = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how",
    "i", "if", "in", "is", "it", "its", "long", "many", "much", "must", "of", "on", "or", "should",
    "the", "their", "them", "there", "they", "this", "to", "was", "we", "what", "when", "where",
    "which", "who", "why", "will", "with", "you", "your", "after", "before", "any", "my", "our",
    "us", "has", "have", "need", "get", "allowed",
}
STOPWORDS = _STOPWORDS_FR | _STOPWORDS_EN

_FR_MARKERS = {"le", "la", "les", "des", "est", "pour", "dans", "une", "du", "quel", "quelle",
               "combien", "comment", "sont", "jours", "peut"}
_EN_MARKERS = {"the", "is", "are", "what", "how", "for", "must", "can", "of", "many", "much",
               "days", "does", "which"}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-ZÀ-ÖØ-Ý0-9])")


def strip_accents(text: str) -> str:
    """Remove diacritics so that 'délai' and 'delai' match."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize(text: str) -> str:
    return strip_accents(text.lower())


def _light_stem(token: str) -> str:
    """Very light plural stemming that is safe for both French and English."""
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    if len(token) > 4 and token.endswith("x"):
        return token[:-1]
    return token


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    tokens = _TOKEN_RE.findall(normalize(text))
    if not keep_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [_light_stem(t) for t in tokens]


def detect_language(text: str) -> str:
    """Return 'fr' or 'en' using stop-word counts (good enough for routing messages)."""
    words = _TOKEN_RE.findall(normalize(text))
    fr = sum(w in _FR_MARKERS for w in words)
    en = sum(w in _EN_MARKERS for w in words)
    if fr == en:
        return "fr" if re.search(r"[éèêàçù]", text.lower()) else "en"
    return "fr" if fr > en else "en"


def split_sentences(text: str) -> list[str]:
    parts = _SENTENCE_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def stems(text: str, length: int = 5) -> set[str]:
    """Prefix stems ('rembourse', 'remboursement' -> 'rembo') for fuzzy word matching."""
    return {token[:length] for token in tokenize(text)}

"""Bilingual text normalization used by deterministic safety matching."""

import re
import unicodedata

from medical_chatbot.chat import Language


ARABIC_CHARACTER = re.compile(r"[\u0600-\u06ff]")

_ARABIC_DIACRITICS_AND_TATWEEL = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u0640]")
_ALEF_VARIANTS = re.compile(r"[أإآٱ]")
_CONTRACTIONS = (
    (re.compile(r"\bcan['’]t\b"), "can not"),
    (re.compile(r"\bcannot\b"), "can not"),
    (re.compile(r"\bwon['’]t\b"), "will not"),
    (re.compile(r"n['’]t\b"), " not"),
)
# Negation should not cross these boundaries: "no fever, but chest pain".
_CLAUSE_BREAK = re.compile(r"[.!?;:,،؛؟\n]|\bbut\b|\bhowever\b|لكن")
_TOKEN = re.compile(r"\w+")

# Attached Arabic prefixes: conjunctions, prepositions, and the definite article.
ARABIC_PREFIXES = (
    "و", "ف", "ب", "ل", "ك",
    "ال", "وب", "فب", "وال", "بال", "فال", "لل", "ولل",
)


def detect_language(text: str) -> Language:
    return Language.ARABIC if ARABIC_CHARACTER.search(text) else Language.ENGLISH


def normalize(text: str) -> str:
    """Fold case, spelling variants, and contractions to one comparable form."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _ARABIC_DIACRITICS_AND_TATWEEL.sub("", text)
    text = _ALEF_VARIANTS.sub("ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    for pattern, replacement in _CONTRACTIONS:
        text = pattern.sub(replacement, text)
    return text


def tokenize(text: str) -> tuple[str, ...]:
    return tuple(_TOKEN.findall(normalize(text)))


def split_clauses(text: str) -> list[tuple[str, ...]]:
    """Split text into token sequences that negation cannot cross."""
    clauses = []
    for part in _CLAUSE_BREAK.split(normalize(text)):
        tokens = tuple(_TOKEN.findall(part))
        if tokens:
            clauses.append(tokens)
    return clauses


def token_matches(text_token: str, term_token: str) -> bool:
    if text_token == term_token:
        return True
    if not ARABIC_CHARACTER.search(term_token):
        return False
    return any(text_token == prefix + term_token for prefix in ARABIC_PREFIXES)


def find_phrase(tokens: tuple[str, ...], phrase: tuple[str, ...]) -> list[int]:
    """Return every start index where the phrase appears in the token sequence."""
    width = len(phrase)
    return [
        start
        for start in range(len(tokens) - width + 1)
        if all(
            token_matches(tokens[start + offset], phrase[offset])
            for offset in range(width)
        )
    ]

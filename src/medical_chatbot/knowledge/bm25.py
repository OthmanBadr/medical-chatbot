"""Bilingual BM25 retrieval over the hospital's medical knowledge base."""

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from medical_chatbot.chat import Language
from medical_chatbot.knowledge.dataset import load_medical_knowledge
from medical_chatbot.knowledge.interfaces import RetrievedPassage
from medical_chatbot.safety.text import ARABIC_CHARACTER, tokenize


# Stop words are written already normalized (alef forms folded, ى→ي, ة→ه).
STOP_WORDS = frozenset(
    {
        # English
        "a", "an", "the", "i", "ive", "im", "me", "my", "we", "our", "you",
        "your", "he", "she", "it", "its", "they", "them", "is", "am", "are",
        "was", "were", "be", "been", "being", "have", "has", "had", "having",
        "do", "does", "did", "of", "in", "on", "at", "to", "for", "from",
        "with", "and", "or", "but", "if", "so", "what", "which", "who",
        "how", "when", "why", "this", "that", "these", "those", "there",
        "can", "could", "should", "would", "will", "may", "might", "about",
        "very", "too", "just", "also", "some", "any", "since", "ago", "for",
        "day", "days", "two", "three", "s", "t", "m", "ve", "get", "got",
        "been", "really", "please", "now", "today", "yesterday", "like",
        "keep", "keeps", "up", "after", "when", "time", "lot", "bit", "feel", "feeling",
        # Arabic
        "في", "من", "علي", "عن", "الي", "مع", "او", "ان", "انا", "انت",
        "هو", "هي", "هل", "ما", "ماذا", "لي", "عندي", "عنده", "عندها",
        "منذ", "كان", "كانت", "هذا", "هذه", "ذلك", "التي", "الذي", "قد",
        "ايه", "اعمل", "افعل", "يجب", "ممكن", "جدا", "يوم", "ايام",
        "يومين", "بقالي", "احس", "حاسس", "شو", "عشان", "لان", "بس",
        "اليوم", "امس", "الان", "دلوقتي",
    }
)

_ARABIC_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ب", "ف", "ل")
_ARABIC_SUFFIXES = ("ات", "ون", "ين", "ها", "هم", "ي", "ه")


def _stem_arabic(token: str) -> str:
    for prefix in _ARABIC_PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            token = token[len(prefix) :]
            break
    for suffix in _ARABIC_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            break
    return token


def _stem_english(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        token = token[:-1]
    if len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    if len(token) > 4 and token.endswith("e"):
        token = token[:-1]
    return token


def analyze(text: str) -> list[str]:
    """Normalize, drop stop words, and lightly stem English and Arabic text."""
    terms = []
    for token in tokenize(text):
        if token in STOP_WORDS or token.isdigit():
            continue
        if ARABIC_CHARACTER.search(token):
            terms.append(_stem_arabic(token))
        else:
            terms.append(_stem_english(token))
    return terms


class _FieldIndex:
    """Term statistics for one text field across a set of passages."""

    def __init__(self, documents: Sequence[list[str]]) -> None:
        self.term_counts = [Counter(terms) for terms in documents]
        self.lengths = [len(terms) for terms in documents]
        self.document_frequency: Counter[str] = Counter(
            term for counts in self.term_counts for term in counts
        )
        self.average_length = (
            sum(self.lengths) / len(self.lengths) if self.lengths else 0
        )

    def score(self, position: int, query_terms: set[str], k1: float, b: float) -> float:
        if not self.average_length:
            return 0.0
        counts = self.term_counts[position]
        length_norm = 1 - b + b * self.lengths[position] / self.average_length
        total = 0.0
        for term in query_terms:
            frequency = counts.get(term, 0)
            if frequency:
                total += self._idf(term) * (
                    frequency * (k1 + 1) / (frequency + k1 * length_norm)
                )
        return total

    def _idf(self, term: str) -> float:
        count = len(self.term_counts)
        frequency = self.document_frequency.get(term, 0)
        return math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))


@dataclass(frozen=True, slots=True)
class _LanguageIndex:
    passages: list[RetrievedPassage]
    heading: _FieldIndex
    content: _FieldIndex

    @classmethod
    def build(cls, passages: list[RetrievedPassage]) -> "_LanguageIndex":
        return cls(
            passages=passages,
            heading=_FieldIndex(
                [analyze(" ".join([p.topic, *p.keywords])) for p in passages]
            ),
            content=_FieldIndex([analyze(p.content) for p in passages]),
        )


class BM25MedicalRetriever:
    """Rank approved passages in the user's language with field-weighted BM25.

    The heading (topic and keywords) and the body are scored separately, each
    with its own term statistics, so a word common in body text, such as
    "headache" in many red-flag lists, still identifies the headache topic.
    A passage must match the query in its heading to be returned at all;
    incidental body matches like "feel like" cannot pull in unrelated topics.
    """

    def __init__(
        self,
        passages: Iterable[RetrievedPassage],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        heading_weight: float = 2.0,
        relative_cutoff: float = 0.35,
    ) -> None:
        if not 0 <= relative_cutoff <= 1:
            raise ValueError("relative_cutoff must be between 0 and 1")
        passages = list(passages)
        self._indexes = {
            language: _LanguageIndex.build(
                [passage for passage in passages if passage.language is language]
            )
            for language in Language
        }
        self._k1 = k1
        self._b = b
        self._heading_weight = heading_weight
        self._relative_cutoff = relative_cutoff

    @classmethod
    def from_json(cls, path: str | Path, **kwargs) -> "BM25MedicalRetriever":
        return cls(load_medical_knowledge(path).passages(), **kwargs)

    def retrieve(
        self,
        query: str,
        language: Language,
        limit: int = 3,
    ) -> list[RetrievedPassage]:
        if limit < 1:
            raise ValueError("retrieval limit must be at least 1")

        index = self._indexes[language]
        query_terms = set(analyze(query))
        if not query_terms:
            return []

        scored = []
        for position, passage in enumerate(index.passages):
            heading = index.heading.score(position, query_terms, self._k1, self._b)
            if heading <= 0:
                continue
            body = index.content.score(position, query_terms, self._k1, self._b)
            scored.append((self._heading_weight * heading + body, passage))
        if not scored:
            return []

        scored.sort(key=lambda item: (-item[0], item[1].id))
        threshold = scored[0][0] * self._relative_cutoff
        return [passage for score, passage in scored if score >= threshold][:limit]

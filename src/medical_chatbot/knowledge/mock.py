"""Deterministic medical retrieval for workflow tests."""

import re
import unicodedata

from medical_chatbot.chat import Language
from medical_chatbot.knowledge.interfaces import RetrievedPassage


class MockMedicalRetriever:
    """Rank injected passages using simple keyword overlap."""

    def __init__(self, passages: list[RetrievedPassage]) -> None:
        self._passages = list(passages)

    def retrieve(
        self,
        query: str,
        language: Language,
        limit: int = 3,
    ) -> list[RetrievedPassage]:
        if limit < 1:
            raise ValueError("retrieval limit must be at least 1")

        query_tokens = self._tokens(query)
        ranked: list[tuple[int, RetrievedPassage]] = []

        for passage in self._passages:
            if passage.language is not language:
                continue
            keyword_tokens = {
                token
                for keyword in passage.keywords
                for token in self._tokens(keyword)
            }
            score = len(query_tokens & keyword_tokens)
            if score:
                ranked.append((score, passage))

        ranked.sort(key=lambda item: (-item[0], item[1].id))
        return [passage for _, passage in ranked[:limit]]

    @staticmethod
    def _tokens(value: str) -> set[str]:
        normalized = unicodedata.normalize("NFKC", value).casefold()
        normalized = re.sub(r"[^\w\s]", " ", normalized)
        return set(normalized.split())


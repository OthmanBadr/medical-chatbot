"""Embedding-based retrieval that matches meaning rather than shared words."""

import math
from collections.abc import Iterable, Sequence
from typing import Protocol, runtime_checkable

from medical_chatbot.chat import Language
from medical_chatbot.knowledge.interfaces import RetrievedPassage


@runtime_checkable
class Embedder(Protocol):
    """Turn text into vectors whose cosine similarity reflects meaning.

    Queries and documents are embedded separately because many retrieval
    models (e5, Qwen3-Embedding) expect a different instruction for each.
    """

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def passage_text(passage: RetrievedPassage) -> str:
    """The text embedded for a passage: what it is about, then its body."""
    return f"{passage.topic}. {', '.join(passage.keywords)}. {passage.content}"


def _normalize(vector: Sequence[float]) -> list[float] | None:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return None
    return [value / norm for value in vector]


class DenseMedicalRetriever:
    """Rank passages in the user's language by cosine similarity.

    ``min_similarity`` keeps unrelated questions from returning the
    "least unrelated" passage. Its right value depends on the embedding
    model and should be calibrated against real queries.
    """

    def __init__(
        self,
        passages: Iterable[RetrievedPassage],
        embedder: Embedder,
        *,
        min_similarity: float = 0.5,
    ) -> None:
        if not -1 <= min_similarity <= 1:
            raise ValueError("min_similarity must be between -1 and 1")
        self._passages = list(passages)
        self._embedder = embedder
        self._min_similarity = min_similarity

        vectors = embedder.embed_documents(
            [passage_text(passage) for passage in self._passages]
        )
        if len(vectors) != len(self._passages):
            raise ValueError("embedder returned a different number of vectors")
        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) > 1:
            raise ValueError("embedder returned vectors of different sizes")
        self._dimension = dimensions.pop() if dimensions else 0
        self._vectors = [_normalize(vector) for vector in vectors]

    def retrieve(
        self,
        query: str,
        language: Language,
        limit: int = 3,
    ) -> list[RetrievedPassage]:
        if limit < 1:
            raise ValueError("retrieval limit must be at least 1")

        query_vector = self._embedder.embed_query(query)
        if len(query_vector) != self._dimension:
            raise ValueError("query vector size does not match document vectors")
        normalized_query = _normalize(query_vector)
        if normalized_query is None:
            return []

        scored = []
        for passage, vector in zip(self._passages, self._vectors, strict=True):
            if passage.language is not language or vector is None:
                continue
            similarity = sum(q * d for q, d in zip(normalized_query, vector))
            if similarity >= self._min_similarity:
                scored.append((similarity, passage))

        scored.sort(key=lambda item: (-item[0], item[1].id))
        return [passage for _, passage in scored[:limit]]

from collections.abc import Sequence
from pathlib import Path

import pytest

from medical_chatbot.chat import Language
from medical_chatbot.knowledge import (
    BM25MedicalRetriever,
    DenseMedicalRetriever,
    Embedder,
    HybridMedicalRetriever,
    MedicalRetriever,
    RetrievedPassage,
    load_medical_knowledge,
)


KNOWLEDGE_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "knowledge_base"
    / "medical_knowledge.json"
)
EN = Language.ENGLISH
AR = Language.ARABIC


def passage(passage_id: str, topic: str, language: Language = EN) -> RetrievedPassage:
    return RetrievedPassage(
        id=passage_id,
        language=language,
        topic=topic,
        content=f"About {topic}.",
        keywords=[topic],
    )


class TopicEmbedder:
    """Map texts to fixed vectors by the first known word they contain."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = vectors
        self.document_calls = 0

    def _vector(self, text: str) -> list[float]:
        for word, vector in self._vectors.items():
            if word in text:
                return vector
        return [0.0] * len(next(iter(self._vectors.values())))

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.document_calls += 1
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class ConceptEmbedder:
    """Deterministic stand-in for a real model: one dimension per concept.

    Phrases that mean the same thing share a dimension, which is the
    property that lets a real embedding model match paraphrases.
    """

    CONCEPTS = [
        ["fever", "temperature", "burning up", "حمى", "حرارة", "سخونة", "مولع نار"],
        ["stomach", "tummy", "belly", "abdominal", "بطن", "مغص"],
        ["diarrhea", "loose stool", "bathroom", "إسهال"],
        ["headache", "head", "صداع"],
        ["urine", "urinat", "pee", "بول"],
        ["heartburn", "reflux", "حموضة"],
    ]

    def _vector(self, text: str) -> list[float]:
        lowered = text.casefold()
        return [
            float(sum(lowered.count(term) for term in terms))
            for terms in self.CONCEPTS
        ]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        # Real models represent what a passage is about, not every word it
        # mentions once, so the fake embeds only its topic and keywords.
        return [self._vector(". ".join(text.split(". ")[:2])) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FixedRetriever:
    def __init__(self, results: list[RetrievedPassage]) -> None:
        self._results = results
        self.limits: list[int] = []

    def retrieve(self, query, language, limit=3):
        self.limits.append(limit)
        return self._results[:limit]


class FailingRetriever:
    def retrieve(self, query, language, limit=3):
        raise ConnectionError("embedding service unavailable")


A, B, C, D = (passage(name, name) for name in ("a", "b", "c", "d"))


def ids(passages: list[RetrievedPassage]) -> list[str]:
    return [item.id for item in passages]


# --- dense retriever -------------------------------------------------------


def test_fakes_satisfy_protocols() -> None:
    assert isinstance(ConceptEmbedder(), Embedder)
    dense = DenseMedicalRetriever([A], ConceptEmbedder())
    assert isinstance(dense, MedicalRetriever)
    assert isinstance(HybridMedicalRetriever(dense, dense), MedicalRetriever)


def test_dense_ranks_by_cosine_similarity() -> None:
    embedder = TopicEmbedder({"a": [1.0, 0.0], "b": [0.6, 0.8], "query": [0.8, 0.6]})
    dense = DenseMedicalRetriever([A, B], embedder, min_similarity=0.0)

    assert ids(dense.retrieve("query", EN)) == ["b", "a"]


def test_dense_documents_are_embedded_once_at_startup() -> None:
    embedder = TopicEmbedder({"a": [1.0, 0.0]})
    dense = DenseMedicalRetriever([A], embedder)

    dense.retrieve("a", EN)
    dense.retrieve("a", EN)

    assert embedder.document_calls == 1


def test_dense_min_similarity_filters_unrelated_passages() -> None:
    embedder = TopicEmbedder({"a": [1.0, 0.0], "b": [0.0, 1.0], "query": [1.0, 0.1]})
    dense = DenseMedicalRetriever([A, B], embedder, min_similarity=0.5)

    assert ids(dense.retrieve("query", EN)) == ["a"]


def test_dense_returns_nothing_for_an_empty_query_vector() -> None:
    dense = DenseMedicalRetriever([A], TopicEmbedder({"a": [1.0, 0.0]}))

    assert dense.retrieve("unknown words", EN) == []


def test_dense_filters_by_language() -> None:
    arabic = passage("a_ar", "a", AR)
    dense = DenseMedicalRetriever(
        [A, arabic],
        TopicEmbedder({"a": [1.0, 0.0]}),
    )

    assert ids(dense.retrieve("a", AR)) == ["a_ar"]


def test_dense_rejects_inconsistent_vectors() -> None:
    class BrokenEmbedder:
        def embed_documents(self, texts):
            return [[1.0, 0.0], [1.0]]

        def embed_query(self, text):
            return [1.0, 0.0]

    with pytest.raises(ValueError, match="different sizes"):
        DenseMedicalRetriever([A, B], BrokenEmbedder())

    dense = DenseMedicalRetriever([A], TopicEmbedder({"a": [1.0, 0.0]}))
    dense._embedder = TopicEmbedder({"a": [1.0, 0.0, 0.0]})
    with pytest.raises(ValueError, match="does not match"):
        dense.retrieve("a", EN)


# --- reciprocal rank fusion ------------------------------------------------


def test_rrf_puts_passages_both_retrievers_agree_on_first() -> None:
    hybrid = HybridMedicalRetriever(
        FixedRetriever([A, B, C]),
        FixedRetriever([B, D]),
    )

    # b: 1/62 + 1/61, a: 1/61, d: 1/62, c: 1/63
    assert ids(hybrid.retrieve("q", EN, limit=4)) == ["b", "a", "d", "c"]


def test_rrf_weights_shift_the_balance() -> None:
    hybrid = HybridMedicalRetriever(
        FixedRetriever([A, B, C]),
        FixedRetriever([B, D]),
        dense_weight=2.0,
    )

    assert ids(hybrid.retrieve("q", EN, limit=3)) == ["b", "d", "a"]


def test_hybrid_asks_each_retriever_for_extra_candidates() -> None:
    lexical, dense = FixedRetriever([A]), FixedRetriever([B])
    hybrid = HybridMedicalRetriever(lexical, dense, candidates=10)

    hybrid.retrieve("q", EN, limit=3)

    assert lexical.limits == [10]
    assert dense.limits == [10]


def test_hybrid_falls_back_to_lexical_when_dense_fails() -> None:
    hybrid = HybridMedicalRetriever(FixedRetriever([A, B]), FailingRetriever())

    assert ids(hybrid.retrieve("q", EN)) == ["a", "b"]


def test_hybrid_validates_its_settings() -> None:
    retriever = FixedRetriever([A])
    with pytest.raises(ValueError):
        HybridMedicalRetriever(retriever, retriever, rrf_k=0)
    with pytest.raises(ValueError):
        HybridMedicalRetriever(retriever, retriever).retrieve("q", EN, limit=0)


# --- on the real knowledge base -------------------------------------------


@pytest.fixture(scope="module")
def real_retrievers() -> tuple[BM25MedicalRetriever, HybridMedicalRetriever]:
    passages = load_medical_knowledge(KNOWLEDGE_PATH).passages()
    lexical = BM25MedicalRetriever(passages)
    dense = DenseMedicalRetriever(passages, ConceptEmbedder(), min_similarity=0.5)
    return lexical, HybridMedicalRetriever(lexical, dense)


@pytest.mark.parametrize(
    ("query", "language", "expected"),
    [
        ("I'm burning up", EN, "fever_adult_en"),
        ("my tummy hurts", EN, "abdominal_pain_en"),
        ("I've been running to the bathroom all day", EN, "diarrhea_en"),
        ("جسمي مولع نار", AR, "fever_adult_ar"),
    ],
)
def test_hybrid_recovers_paraphrases_that_bm25_misses(
    real_retrievers: tuple[BM25MedicalRetriever, HybridMedicalRetriever],
    query: str,
    language: Language,
    expected: str,
) -> None:
    lexical, hybrid = real_retrievers

    assert expected not in ids(lexical.retrieve(query, language))
    assert expected in ids(hybrid.retrieve(query, language))


def test_hybrid_still_returns_nothing_for_unrelated_questions(
    real_retrievers: tuple[BM25MedicalRetriever, HybridMedicalRetriever],
) -> None:
    _, hybrid = real_retrievers

    assert hybrid.retrieve("what's the weather like today", EN) == []

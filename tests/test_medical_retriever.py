import pytest

from medical_chatbot.chat import Language
from medical_chatbot.knowledge import (
    MedicalRetriever,
    MockMedicalRetriever,
    RetrievedPassage,
)


@pytest.fixture
def passages() -> list[RetrievedPassage]:
    return [
        RetrievedPassage(
            id="test_headache_en",
            language=Language.ENGLISH,
            topic="headache",
            content="Test-only English placeholder context for headache.",
            keywords=["headache", "head pain", "fever"],
        ),
        RetrievedPassage(
            id="test_headache_ar",
            language=Language.ARABIC,
            topic="headache",
            content="محتوى تجريبي فقط لاختبار استرجاع معلومات الصداع.",
            keywords=["صداع", "ألم الرأس", "حمى"],
        ),
        RetrievedPassage(
            id="test_rash_en",
            language=Language.ENGLISH,
            topic="rash",
            content="Test-only English placeholder context for skin rash.",
            keywords=["rash", "itching", "skin"],
        ),
    ]


def test_mock_retriever_satisfies_protocol(
    passages: list[RetrievedPassage],
) -> None:
    assert isinstance(MockMedicalRetriever(passages), MedicalRetriever)


def test_retrieval_filters_language_and_matches_keywords(
    passages: list[RetrievedPassage],
) -> None:
    retriever = MockMedicalRetriever(passages)

    english = retriever.retrieve("headache and fever", Language.ENGLISH)
    arabic = retriever.retrieve("عندي صداع وحمى", Language.ARABIC)

    assert [passage.id for passage in english] == ["test_headache_en"]
    assert [passage.id for passage in arabic] == ["test_headache_ar"]


def test_retrieval_ranks_more_keyword_overlap_first(
    passages: list[RetrievedPassage],
) -> None:
    retriever = MockMedicalRetriever(passages)

    results = retriever.retrieve(
        "headache with head pain and fever plus a skin rash",
        Language.ENGLISH,
        limit=1,
    )

    assert [passage.id for passage in results] == ["test_headache_en"]


def test_retrieval_returns_empty_when_nothing_matches(
    passages: list[RetrievedPassage],
) -> None:
    results = MockMedicalRetriever(passages).retrieve(
        "unrelated query",
        Language.ENGLISH,
    )

    assert results == []


def test_retrieval_rejects_invalid_limit(
    passages: list[RetrievedPassage],
) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        MockMedicalRetriever(passages).retrieve(
            "headache",
            Language.ENGLISH,
            limit=0,
        )


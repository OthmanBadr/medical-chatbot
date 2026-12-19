from pathlib import Path

import pytest

from medical_chatbot.chat import ChatRequest, Language, MedicalResponse
from medical_chatbot.knowledge import (
    BM25MedicalRetriever,
    MedicalRetriever,
    RetrievedPassage,
)
from medical_chatbot.knowledge.bm25 import analyze
from medical_chatbot.llm import MockIntentClassifier, MockMedicalResponder
from medical_chatbot.safety import KeywordSafetyRuleEngine, SafetyTriageService
from medical_chatbot.services import HospitalDirectory
from medical_chatbot.workflow import ChatWorkflow


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
KNOWLEDGE_PATH = DATA_DIR / "knowledge_base" / "medical_knowledge.json"

EN = Language.ENGLISH
AR = Language.ARABIC


@pytest.fixture(scope="module")
def retriever() -> BM25MedicalRetriever:
    return BM25MedicalRetriever.from_json(KNOWLEDGE_PATH)


def ids(passages: list[RetrievedPassage]) -> list[str]:
    return [passage.id for passage in passages]


def test_retriever_satisfies_protocol(retriever: BM25MedicalRetriever) -> None:
    assert isinstance(retriever, MedicalRetriever)


@pytest.mark.parametrize(
    ("query", "language", "expected_top"),
    [
        ("my nose is runny and I keep sneezing", EN, "common_cold_en"),
        ("I get heartburn after eating", EN, "heartburn_en"),
        ("my ankle is swollen after I twisted it", EN, "sprain_en"),
        ("I feel dizzy when I stand up", EN, "dizziness_en"),
        ("I can't sleep at night", EN, "insomnia_en"),
        ("my heart is racing", EN, "palpitations_en"),
        ("I keep throwing up", EN, "nausea_vomiting_en"),
        ("burning when I pee", EN, "urinary_tract_infection_en"),
        ("my skin is itchy and red", EN, "skin_rash_en"),
        ("my baby has a fever", EN, "fever_child_en"),
        ("عندي إسهال", AR, "diarrhea_ar"),
        ("وجع في ضهري", AR, "back_pain_ar"),
        ("عندي كحة وبلغم", AR, "cough_ar"),
        ("ابني عنده سخونية", AR, "fever_child_ar"),
        ("حب الشباب في وشي", AR, "acne_ar"),
        ("عندي مغص وانتفاخ", AR, "abdominal_pain_ar"),
        ("أشعر بدوخة", AR, "dizziness_ar"),
    ],
)
def test_common_complaints_rank_the_right_topic_first(
    retriever: BM25MedicalRetriever,
    query: str,
    language: Language,
    expected_top: str,
) -> None:
    assert ids(retriever.retrieve(query, language))[0] == expected_top


def test_task_sample_retrieves_headache_and_fever(
    retriever: BM25MedicalRetriever,
) -> None:
    found = ids(
        retriever.retrieve(
            "I've been having a severe headache and fever for two days, "
            "what should I do?",
            EN,
        )
    )

    assert {"tension_headache_en", "fever_adult_en"} <= set(found)


def test_arabic_headache_and_fever_retrieves_both(
    retriever: BM25MedicalRetriever,
) -> None:
    found = ids(retriever.retrieve("عندي صداع وحرارة من يومين", AR))

    assert {"tension_headache_ar", "fever_adult_ar"} <= set(found)


def test_rewritten_follow_up_keeps_the_original_topic_first(
    retriever: BM25MedicalRetriever,
) -> None:
    found = ids(retriever.retrieve("I have a headache What should I do at night?", EN))

    assert found[0] == "tension_headache_en"


@pytest.mark.parametrize(
    "query",
    ["what's the weather like today", "tell me a joke", "?!", "the and of"],
)
def test_unrelated_queries_return_nothing(
    retriever: BM25MedicalRetriever,
    query: str,
) -> None:
    assert retriever.retrieve(query, EN) == []


def test_results_are_limited_to_the_requested_language(
    retriever: BM25MedicalRetriever,
) -> None:
    assert all(
        passage.language is AR for passage in retriever.retrieve("صداع", AR)
    )
    assert retriever.retrieve("headache", AR) == []


def test_limit_is_respected_and_validated(retriever: BM25MedicalRetriever) -> None:
    assert len(retriever.retrieve("pain", EN, limit=1)) == 1
    with pytest.raises(ValueError):
        retriever.retrieve("pain", EN, limit=0)


def test_passages_carry_their_recommended_specialty(
    retriever: BM25MedicalRetriever,
) -> None:
    top = retriever.retrieve("I get heartburn after eating", EN)[0]

    assert top.recommended_specialty_id == "specialty_gastroenterology"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("headaches", ["headach"]),
        ("Headache", ["headach"]),
        ("coughing", ["cough"]),
        ("بالصداع", ["صداع"]),
        ("الصُّداع", ["صداع"]),
        ("I have a fever", ["fever"]),
    ],
)
def test_analyzer_normalizes_and_stems(text: str, expected: list[str]) -> None:
    assert analyze(text) == expected


def test_workflow_grounds_task_sample_in_the_knowledge_base(
    retriever: BM25MedicalRetriever,
) -> None:
    workflow = ChatWorkflow(
        classifier=MockIntentClassifier(),
        medical_retriever=retriever,
        medical_responder=MockMedicalResponder(),
        directory=HospitalDirectory.from_json(
            DATA_DIR / "hospital" / "hospital_dataset.json"
        ),
        safety_triage=SafetyTriageService(
            KeywordSafetyRuleEngine.from_json(
                DATA_DIR / "knowledge_base" / "safety_rules.json"
            )
        ),
    )

    response = workflow.invoke(
        ChatRequest(
            session_id="session_grounded",
            message=(
                "I've been having a severe headache and fever for two days, "
                "what should I do?"
            ),
        )
    )

    assert isinstance(response, MedicalResponse)
    assert "tension_headache_en" in response.sources
    assert "fever_adult_en" in response.sources

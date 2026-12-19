import pytest

from medical_chatbot.chat import (
    ChatRole,
    ConversationMessage,
    Intent,
    Language,
)
from medical_chatbot.llm import (
    IntentClassifier,
    MedicalResponder,
    MockIntentClassifier,
    MockMedicalResponder,
)
from medical_chatbot.knowledge import RetrievedPassage


def test_mock_adapters_satisfy_application_protocols() -> None:
    assert isinstance(MockIntentClassifier(), IntentClassifier)
    assert isinstance(MockMedicalResponder(), MedicalResponder)


def test_mock_classifier_extracts_english_action_entities() -> None:
    result = MockIntentClassifier().classify(
        "Who are the cardiologists at the Riyadh branch?",
        history=[],
    )

    assert result.intent is Intent.LIST_DOCTORS
    assert result.language is Language.ENGLISH
    assert result.branch_name == "Riyadh"
    assert result.specialty_name == "Cardiology"


def test_mock_classifier_extracts_arabic_booking_entities() -> None:
    result = MockIntentClassifier().classify(
        "أريد حجز موعد مع دكتور سارة في القاهرة",
        history=[],
    )

    assert result.intent is Intent.BOOK_APPOINTMENT
    assert result.language is Language.ARABIC
    assert result.branch_name == "القاهرة"
    assert result.doctor_name == "د. سارة"


def test_mock_medical_responder_returns_grounding_sources() -> None:
    response = MockMedicalResponder().generate(
        message="I have had a headache for two days",
        history=[
            ConversationMessage(
                role=ChatRole.USER,
                content="My symptoms started recently",
            )
        ],
        context=[
            RetrievedPassage(
                id="kb_headache_en",
                language=Language.ENGLISH,
                content="Demonstration medical context.",
                topic="headache",
                keywords=["headache"],
            )
        ],
    )

    assert response.language is Language.ENGLISH
    assert response.sources == ["kb_headache_en"]
    assert "not a diagnosis" in response.answer


def test_mock_medical_responder_refuses_ungrounded_generation() -> None:
    with pytest.raises(ValueError, match="requires retrieved context"):
        MockMedicalResponder().generate(
            message="I have a headache",
            history=[],
            context=[],
        )


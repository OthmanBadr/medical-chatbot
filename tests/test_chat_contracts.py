import pytest
from pydantic import TypeAdapter, ValidationError

from medical_chatbot.chat import (
    ActionName,
    ActionResponse,
    ActionStatus,
    BranchesData,
    ChatRequest,
    ChatResponse,
    ClarificationOption,
    Intent,
    IntentResult,
    Language,
    MedicalResponse,
    MessageResponse,
    Urgency,
)
from medical_chatbot.domain import Branch, LocalizedText


response_adapter = TypeAdapter(ChatResponse)


def test_chat_request_rejects_blank_messages() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(session_id="session_123", message="   ")


def test_intent_result_holds_extracted_human_names() -> None:
    result = IntentResult(
        intent=Intent.LIST_DOCTORS,
        language=Language.ENGLISH,
        branch_name="Riyadh",
        specialty_name="Cardiology",
    )

    assert result.branch_name == "Riyadh"
    assert result.doctor_name is None


def test_medical_response_is_selected_by_discriminator() -> None:
    response = response_adapter.validate_python(
        {
            "type": "medical",
            "language": "ar",
            "answer": "يُنصح بمراجعة الطبيب إذا استمرت الأعراض.",
            "urgency": "soon",
            "suggested_specialty_id": "specialty_general_medicine",
            "sources": ["kb_fever_ar"],
        }
    )

    assert isinstance(response, MedicalResponse)
    assert response.language is Language.ARABIC


def test_ready_action_response_requires_structured_data() -> None:
    cairo = Branch(
        id="branch_cairo",
        hospital_id="hospital_al_raya",
        name=LocalizedText(en="Cairo Branch", ar="فرع القاهرة"),
        city=LocalizedText(en="Cairo", ar="القاهرة"),
        country=LocalizedText(en="Egypt", ar="مصر"),
        specialty_ids=["specialty_neurology"],
    )
    response = ActionResponse(
        action=ActionName.LIST_BRANCHES,
        status=ActionStatus.READY,
        data=BranchesData(branches=[cairo]),
    )

    assert response.type == "action"
    assert response.data is not None


def test_ready_action_without_data_is_rejected() -> None:
    with pytest.raises(ValidationError, match="require data"):
        ActionResponse(
            action=ActionName.LIST_DOCTORS,
            status=ActionStatus.READY,
        )


def test_ready_action_rejects_mismatched_data_type() -> None:
    with pytest.raises(ValidationError, match="requires DoctorsData"):
        ActionResponse(
            action=ActionName.LIST_DOCTORS,
            status=ActionStatus.READY,
            data=BranchesData(branches=[]),
        )


def test_clarification_requires_missing_fields_and_question() -> None:
    response = ActionResponse(
        action=ActionName.BOOK_APPOINTMENT,
        status=ActionStatus.NEEDS_CLARIFICATION,
        missing_fields=["branch"],
        question="Which branch would you prefer?",
    )

    assert response.data is None
    assert response.missing_fields == ["branch"]


def test_chat_response_rejects_unknown_discriminator() -> None:
    with pytest.raises(ValidationError):
        response_adapter.validate_python(
            {
                "type": "mixed",
                "language": "en",
                "answer": "Invalid mixed response",
                "urgency": "routine",
            }
        )



def test_ready_action_cannot_carry_clarification_options() -> None:
    with pytest.raises(ValidationError):
        ActionResponse(
            action=ActionName.LIST_BRANCHES,
            status=ActionStatus.READY,
            data=BranchesData(branches=[]),
            options=[
                ClarificationOption(
                    id="branch_cairo",
                    name=LocalizedText(en="Cairo Branch", ar="فرع القاهرة"),
                )
            ],
        )


def test_chat_response_parses_plain_message_type() -> None:
    response = response_adapter.validate_python(
        {"type": "message", "language": "en", "answer": "Hello!"}
    )

    assert isinstance(response, MessageResponse)

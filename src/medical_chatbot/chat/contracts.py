"""Validated inputs, internal classifications, and chatbot outputs."""

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from medical_chatbot.domain import Branch, Doctor, Hospital, LocalizedText, Specialty


NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
SessionId = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=3,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    ),
]


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Language(StrEnum):
    ARABIC = "ar"
    ENGLISH = "en"


class ChatRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class Intent(StrEnum):
    MEDICAL_QUESTION = "medical_question"
    LIST_BRANCHES = "list_branches"
    LIST_SPECIALTIES = "list_specialties"
    LIST_DOCTORS = "list_doctors"
    FIND_DOCTOR = "find_doctor"
    BOOK_APPOINTMENT = "book_appointment"
    SMALL_TALK = "small_talk"
    UNKNOWN = "unknown"


class ActionName(StrEnum):
    LIST_BRANCHES = "list_branches"
    LIST_SPECIALTIES = "list_specialties"
    LIST_DOCTORS = "list_doctors"
    FIND_DOCTOR = "find_doctor"
    BOOK_APPOINTMENT = "book_appointment"
    UNKNOWN = "unknown"


class ActionStatus(StrEnum):
    READY = "ready"
    NEEDS_CLARIFICATION = "needs_clarification"


class Urgency(StrEnum):
    ROUTINE = "routine"
    SOON = "soon"
    URGENT = "urgent"
    EMERGENCY = "emergency"


class ChatRequest(ContractModel):
    session_id: SessionId
    message: NonEmptyText


class ConversationMessage(ContractModel):
    role: ChatRole
    content: NonEmptyText


class IntentResult(ContractModel):
    """Structured interpretation produced by the language model."""

    intent: Intent
    language: Language
    branch_name: NonEmptyText | None = None
    specialty_name: NonEmptyText | None = None
    doctor_name: NonEmptyText | None = None


class BranchesData(ContractModel):
    branches: list[Branch]


class SpecialtiesData(ContractModel):
    branch: Branch
    specialties: list[Specialty]


class DoctorsData(ContractModel):
    branch: Branch | None = None
    specialty: Specialty | None = None
    doctors: list[Doctor]


class BookingData(ContractModel):
    hospital: Hospital
    branch: Branch
    specialty: Specialty
    doctor: Doctor


ActionData = BranchesData | SpecialtiesData | DoctorsData | BookingData

ACTION_DATA_TYPES: dict[ActionName, type[ContractModel]] = {
    ActionName.LIST_BRANCHES: BranchesData,
    ActionName.LIST_SPECIALTIES: SpecialtiesData,
    ActionName.LIST_DOCTORS: DoctorsData,
    ActionName.FIND_DOCTOR: DoctorsData,
    ActionName.BOOK_APPOINTMENT: BookingData,
}


class MedicalResponse(ContractModel):
    type: Literal["medical"] = "medical"
    language: Language
    answer: NonEmptyText
    urgency: Urgency
    suggested_specialty_id: str | None = None
    sources: list[str] = Field(default_factory=list)


class BookingDraft(ContractModel):
    """Booking details gathered so far in a conversation, as verified ids."""

    branch_id: str | None = None
    specialty_id: str | None = None
    doctor_id: str | None = None


class ConversationState(ContractModel):
    """Structured memory carried between turns of one session."""

    booking: BookingDraft = Field(default_factory=BookingDraft)
    pending_action: ActionName | None = None
    booking_offered: bool = False


class ClarificationOption(ContractModel):
    """One verified choice the user can pick to answer a clarification."""

    id: NonEmptyText
    name: LocalizedText


class MessageResponse(ContractModel):
    """Conversational text that is neither medical advice nor an action."""

    type: Literal["message"] = "message"
    language: Language
    answer: NonEmptyText


class ActionResponse(ContractModel):
    type: Literal["action"] = "action"
    action: ActionName
    status: ActionStatus
    data: ActionData | None = None
    missing_fields: list[str] = Field(default_factory=list)
    question: NonEmptyText | None = None
    options: list[ClarificationOption] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_status_fields(self) -> Self:
        if self.status is ActionStatus.READY:
            if self.data is None:
                raise ValueError("ready action responses require data")
            if self.missing_fields or self.question is not None or self.options:
                raise ValueError(
                    "ready action responses cannot contain clarification fields"
                )
            expected_data_type = ACTION_DATA_TYPES.get(self.action)
            if expected_data_type is None:
                raise ValueError(f"action '{self.action}' cannot have ready status")
            if not isinstance(self.data, expected_data_type):
                raise ValueError(
                    f"action '{self.action}' requires "
                    f"{expected_data_type.__name__}"
                )

        if self.status is ActionStatus.NEEDS_CLARIFICATION:
            if self.data is not None:
                raise ValueError("clarification responses cannot contain action data")
            if not self.missing_fields:
                raise ValueError("clarification responses require missing_fields")
            if self.question is None:
                raise ValueError("clarification responses require a question")

        return self


ChatResponse = Annotated[
    MedicalResponse | ActionResponse | MessageResponse,
    Field(discriminator="type"),
]


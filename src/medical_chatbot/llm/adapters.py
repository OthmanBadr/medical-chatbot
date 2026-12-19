"""Model-backed implementations of the application's model Protocols.

Each adapter builds a prompt, calls the model server, validates the reply
with Pydantic, and leaves facts (ids, language, safety policy) to
deterministic code.
"""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from medical_chatbot.chat import (
    ConversationMessage,
    Intent,
    IntentResult,
    MedicalResponse,
    Urgency,
)
from medical_chatbot.knowledge import RetrievedPassage
from medical_chatbot.llm.openai_compatible import ModelOutputError, OpenAICompatibleClient
from medical_chatbot.llm.prompts import (
    INTENT_SYSTEM_PROMPT,
    LANGUAGE_NAMES,
    MEDICAL_SYSTEM_PROMPT,
    TRIAGE_SYSTEM_PROMPT,
    format_history,
    with_history,
)
from medical_chatbot.safety.contracts import ModelTriageResult, TriageLevel
from medical_chatbot.safety.text import detect_language


class _IntentExtraction(BaseModel):
    """What the model decides; language is detected by code instead."""

    model_config = ConfigDict(extra="forbid")

    intent: Intent
    branch_name: str | None
    specialty_name: str | None
    doctor_name: str | None


def _clean_name(value: str | None) -> str | None:
    if value is None:
        return None
    value = " ".join(value.split())
    return value or None


class LLMIntentClassifier:
    """Classify intent and copy entity names with a language model."""

    def __init__(
        self,
        client: OpenAICompatibleClient,
        model: str,
        *,
        max_tokens: int = 200,
    ) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    def classify(
        self,
        message: str,
        history: Sequence[ConversationMessage],
    ) -> IntentResult:
        extraction = self._client.complete_json(
            model=self._model,
            messages=[
                {"role": "system", "content": INTENT_SYSTEM_PROMPT},
                {"role": "user", "content": with_history(message, history)},
            ],
            output_type=_IntentExtraction,
            max_tokens=self._max_tokens,
        )
        return IntentResult(
            intent=extraction.intent,
            # Script detection is exact; no reason to let the model guess it.
            language=detect_language(message),
            branch_name=_clean_name(extraction.branch_name),
            specialty_name=_clean_name(extraction.specialty_name),
            doctor_name=_clean_name(extraction.doctor_name),
        )


class _TriageAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: TriageLevel
    warning_signs: list[str]
    negated_signs: list[str]
    reason: str


def _clean_signs(values: list[str]) -> list[str]:
    return [cleaned for value in values if (cleaned := _clean_name(value))]


class LLMSafetyTriageModel:
    """Assess warning signs, including indirect and dialect phrasing.

    Only the assessment comes from the model. ``SafetyTriageService`` decides
    how it combines with the rules: it can raise the level, never lower it.
    """

    def __init__(
        self,
        client: OpenAICompatibleClient,
        model: str,
        *,
        max_tokens: int = 250,
    ) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    def assess(
        self,
        message: str,
        history: Sequence[ConversationMessage],
    ) -> ModelTriageResult:
        assessment = self._client.complete_json(
            model=self._model,
            messages=[
                {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
                {"role": "user", "content": with_history(message, history)},
            ],
            output_type=_TriageAssessment,
            max_tokens=self._max_tokens,
        )
        return ModelTriageResult(
            level=assessment.level,
            warning_signs=_clean_signs(assessment.warning_signs),
            negated_signs=_clean_signs(assessment.negated_signs),
            reason=_clean_name(assessment.reason) or "no reason given",
        )


class _MedicalDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    urgency: Literal["routine", "soon"]
    suggested_specialty_id: str | None


def _format_passages(context: Sequence[RetrievedPassage]) -> str:
    return "\n\n".join(
        f"[{passage.id}] topic: {passage.topic}; "
        f"specialty: {passage.recommended_specialty_id or 'none'}\n{passage.content}"
        for passage in context
    )


class LLMMedicalResponder:
    """Write a grounded, empathetic answer from retrieved passages.

    The answer language comes from the message, not the model. Sources are
    the passages supplied, and a specialty the model invents is replaced by
    the top passage's specialty, so neither can point outside the data.
    """

    def __init__(
        self,
        client: OpenAICompatibleClient,
        model: str,
        *,
        max_tokens: int = 700,
    ) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    def generate(
        self,
        message: str,
        history: Sequence[ConversationMessage],
        context: Sequence[RetrievedPassage],
    ) -> MedicalResponse:
        if not context:
            raise ValueError("medical response generation requires retrieved context")

        language = detect_language(message)
        user_turn = f"Reference passages:\n{_format_passages(context)}\n\n"
        if history:
            user_turn += f"Recent conversation:\n{format_history(history)}\n\n"
        user_turn += f"Patient's message:\n{message}"

        draft = self._client.complete_json(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": MEDICAL_SYSTEM_PROMPT.format(
                        language_name=LANGUAGE_NAMES[language]
                    ),
                },
                {"role": "user", "content": user_turn},
            ],
            output_type=_MedicalDraft,
            max_tokens=self._max_tokens,
        )
        answer = draft.answer.strip()
        if not answer:
            raise ModelOutputError("model returned an empty medical answer")

        known_specialties = [
            passage.recommended_specialty_id
            for passage in context
            if passage.recommended_specialty_id
        ]
        specialty_id = draft.suggested_specialty_id
        if specialty_id not in known_specialties:
            specialty_id = known_specialties[0] if known_specialties else None

        return MedicalResponse(
            language=language,
            answer=answer,
            urgency=Urgency(draft.urgency),
            suggested_specialty_id=specialty_id,
            sources=[passage.id for passage in context],
        )

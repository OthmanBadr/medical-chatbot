"""Model-backed implementations of the application's model Protocols.

Each adapter builds a prompt, calls the model server, validates the reply
with Pydantic, and leaves facts (ids, language, safety policy) to
deterministic code.
"""

import logging
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from medical_chatbot.chat import (
    ConversationMessage,
    Intent,
    IntentResult,
    MedicalResponse,
    Urgency,
)
from medical_chatbot.knowledge import RetrievedPassage
from medical_chatbot.llm.interfaces import NoMatchingGuidance
from medical_chatbot.llm.openai_compatible import ModelServerError, OpenAICompatibleClient
from medical_chatbot.llm.prompts import (
    INTENT_SYSTEM_PROMPT,
    LANGUAGE_NAMES,
    MEDICAL_SYSTEM_PROMPT,
    RELEVANCE_SYSTEM_PROMPT,
    TRIAGE_SYSTEM_PROMPT,
    format_history,
    with_history,
)
from medical_chatbot.safety.contracts import ModelTriageResult, TriageLevel
from medical_chatbot.safety.text import detect_language


logger = logging.getLogger(__name__)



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
        max_tokens: int = 400,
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


def _format_passages(context: Sequence[RetrievedPassage]) -> str:
    return "\n\n".join(
        f"[{passage.id}] topic: {passage.topic}; "
        f"specialty: {passage.recommended_specialty_id or 'none'}\n{passage.content}"
        for passage in context
    )


class _PassageRelevance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matching_passage_ids: list[str]


class LLMRelevanceChecker:
    """Keep only the retrieved passages that are about the patient's problem.

    Search can return passages that share words with the question but not its
    meaning ("burned my hand" finds heartburn). Writing an answer from them
    invents advice, and a small model does not reliably refuse while writing.
    A separate yes/no judgement is something it does well.
    """

    def __init__(
        self,
        client: OpenAICompatibleClient,
        model: str,
        *,
        max_tokens: int = 150,
    ) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    def select(
        self,
        message: str,
        history: Sequence[ConversationMessage],
        context: Sequence[RetrievedPassage],
    ) -> list[RetrievedPassage]:
        listing = "\n\n".join(
            f"[{passage.id}] {passage.topic} "
            f"(also called: {', '.join(passage.keywords)})\n{passage.content}"
            for passage in context
        )
        result = self._client.complete_json(
            model=self._model,
            messages=[
                {"role": "system", "content": RELEVANCE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Reference passages:\n{listing}\n\n"
                    + with_history(message, history),
                },
            ],
            output_type=_PassageRelevance,
            max_tokens=self._max_tokens,
        )
        chosen = set(result.matching_passage_ids)
        # Keep search order; ignore any id the model made up.
        return [passage for passage in context if passage.id in chosen]


class LLMMedicalResponder:
    """Write a grounded, empathetic answer from retrieved passages.

    The model writes plain text only. Structured fields come from code: the
    language from the message, the specialty and sources from the passages,
    and urgency from the safety triage (which the workflow applies), so none
    of them can point outside the data. Plain text also matters for cost: in
    JSON mode the same Arabic answer took about five times as many tokens.
    """

    def __init__(
        self,
        client: OpenAICompatibleClient,
        model: str,
        *,
        max_tokens: int = 600,
        relevance: "LLMRelevanceChecker | None" = None,
    ) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        self._relevance = relevance

    def generate(
        self,
        message: str,
        history: Sequence[ConversationMessage],
        context: Sequence[RetrievedPassage],
    ) -> MedicalResponse:
        if not context:
            raise ValueError("medical response generation requires retrieved context")

        if self._relevance is not None:
            try:
                matching = self._relevance.select(message, history, context)
            except ModelServerError:
                # Fail open: answer from all passages, as without the check.
                logger.warning("relevance check failed; using all passages", exc_info=True)
            else:
                if not matching:
                    raise NoMatchingGuidance(message)
                context = matching

        language = detect_language(message)
        user_turn = f"Reference passages:\n{_format_passages(context)}\n\n"
        if history:
            user_turn += f"Recent conversation:\n{format_history(history)}\n\n"
        user_turn += f"Patient's message:\n{message}"

        answer = self._client.complete_text(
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
            max_tokens=self._max_tokens,
        )
        specialty_id = next(
            (
                passage.recommended_specialty_id
                for passage in context
                if passage.recommended_specialty_id
            ),
            None,
        )
        return MedicalResponse(
            language=language,
            answer=answer,
            urgency=Urgency.ROUTINE,
            suggested_specialty_id=specialty_id,
            sources=[passage.id for passage in context],
        )

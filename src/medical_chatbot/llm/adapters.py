"""Model-backed implementations of the application's model Protocols.

Each adapter builds a prompt, calls the model server, validates the reply
with Pydantic, and leaves facts (ids, language, safety policy) to
deterministic code.
"""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from medical_chatbot.chat import ConversationMessage, Intent, IntentResult
from medical_chatbot.llm.openai_compatible import OpenAICompatibleClient
from medical_chatbot.llm.prompts import INTENT_SYSTEM_PROMPT, with_history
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

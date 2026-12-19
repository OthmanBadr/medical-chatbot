"""Application-specific capabilities required from language models."""

from typing import Protocol, Sequence, runtime_checkable

from medical_chatbot.chat import ConversationMessage, IntentResult, MedicalResponse
from medical_chatbot.knowledge import RetrievedPassage


@runtime_checkable
class IntentClassifier(Protocol):
    """Interpret a user message as a validated chatbot intent."""

    def classify(
        self,
        message: str,
        history: Sequence[ConversationMessage],
    ) -> IntentResult: ...


@runtime_checkable
class QueryRewriter(Protocol):
    """Turn a follow-up message into a standalone retrieval query."""

    def rewrite(
        self,
        message: str,
        history: Sequence[ConversationMessage],
    ) -> str: ...


class NoMatchingGuidance(Exception):
    """None of the retrieved passages is about the patient's problem."""


@runtime_checkable
class MedicalResponder(Protocol):
    """Generate a grounded medical response from retrieved passages.

    Implementations must not add a booking offer to the answer: the workflow
    appends one deterministically so it is never missing or duplicated. They
    raise ``NoMatchingGuidance`` when the passages do not cover the question,
    so the workflow can answer that it has no guidance instead.
    """

    def generate(
        self,
        message: str,
        history: Sequence[ConversationMessage],
        context: Sequence[RetrievedPassage],
    ) -> MedicalResponse: ...


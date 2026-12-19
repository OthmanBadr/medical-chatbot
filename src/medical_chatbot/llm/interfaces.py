"""Application-specific capabilities required from language models."""

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

from medical_chatbot.chat import ConversationMessage, IntentResult, MedicalResponse


@dataclass(frozen=True, slots=True)
class RetrievedPassage:
    """A small piece of medical knowledge supplied to response generation."""

    id: str
    content: str


@runtime_checkable
class IntentClassifier(Protocol):
    """Interpret a user message as a validated chatbot intent."""

    def classify(
        self,
        message: str,
        history: Sequence[ConversationMessage],
    ) -> IntentResult: ...


@runtime_checkable
class MedicalResponder(Protocol):
    """Generate a grounded medical response from retrieved passages."""

    def generate(
        self,
        message: str,
        history: Sequence[ConversationMessage],
        context: Sequence[RetrievedPassage],
    ) -> MedicalResponse: ...


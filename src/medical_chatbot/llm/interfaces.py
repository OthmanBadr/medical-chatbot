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
class MedicalResponder(Protocol):
    """Generate a grounded medical response from retrieved passages.

    Implementations must not add a booking offer to the answer: the workflow
    appends one deterministically so it is never missing or duplicated.
    """

    def generate(
        self,
        message: str,
        history: Sequence[ConversationMessage],
        context: Sequence[RetrievedPassage],
    ) -> MedicalResponse: ...


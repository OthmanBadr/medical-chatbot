"""Language-model capability interfaces and adapters."""

from medical_chatbot.llm.interfaces import (
    IntentClassifier,
    MedicalResponder,
    RetrievedPassage,
)
from medical_chatbot.llm.mock import MockIntentClassifier, MockMedicalResponder

__all__ = [
    "IntentClassifier",
    "MedicalResponder",
    "MockIntentClassifier",
    "MockMedicalResponder",
    "RetrievedPassage",
]


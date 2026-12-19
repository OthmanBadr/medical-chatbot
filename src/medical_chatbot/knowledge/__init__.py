"""Medical knowledge retrieval contracts and implementations."""

from medical_chatbot.knowledge.interfaces import MedicalRetriever, RetrievedPassage
from medical_chatbot.knowledge.mock import MockMedicalRetriever

__all__ = ["MedicalRetriever", "MockMedicalRetriever", "RetrievedPassage"]


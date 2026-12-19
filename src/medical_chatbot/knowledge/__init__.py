"""Medical knowledge retrieval contracts and implementations."""

from medical_chatbot.knowledge.dataset import (
    KnowledgeEntry,
    MedicalKnowledgeBase,
    load_medical_knowledge,
)
from medical_chatbot.knowledge.interfaces import MedicalRetriever, RetrievedPassage
from medical_chatbot.knowledge.mock import MockMedicalRetriever

__all__ = [
    "KnowledgeEntry",
    "MedicalKnowledgeBase",
    "MedicalRetriever",
    "MockMedicalRetriever",
    "RetrievedPassage",
    "load_medical_knowledge",
]

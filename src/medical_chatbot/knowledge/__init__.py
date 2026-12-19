"""Medical knowledge retrieval contracts and implementations."""

from medical_chatbot.knowledge.bm25 import BM25MedicalRetriever
from medical_chatbot.knowledge.dataset import (
    KnowledgeEntry,
    MedicalKnowledgeBase,
    load_medical_knowledge,
)
from medical_chatbot.knowledge.dense import DenseMedicalRetriever, Embedder
from medical_chatbot.knowledge.hybrid import HybridMedicalRetriever
from medical_chatbot.knowledge.interfaces import MedicalRetriever, RetrievedPassage
from medical_chatbot.knowledge.mock import MockMedicalRetriever

__all__ = [
    "BM25MedicalRetriever",
    "DenseMedicalRetriever",
    "Embedder",
    "HybridMedicalRetriever",
    "KnowledgeEntry",
    "MedicalKnowledgeBase",
    "MedicalRetriever",
    "MockMedicalRetriever",
    "RetrievedPassage",
    "load_medical_knowledge",
]

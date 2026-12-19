"""Assemble the production chatbot: real adapters in place of the mocks.

Run with:  uvicorn medical_chatbot.bootstrap:create_production_app --factory
"""

import logging

import httpx
from fastapi import FastAPI

from medical_chatbot.api.app import create_app
from medical_chatbot.config import Settings
from medical_chatbot.knowledge import (
    BM25MedicalRetriever,
    DenseMedicalRetriever,
    HybridMedicalRetriever,
    load_medical_knowledge,
)
from medical_chatbot.knowledge.embeddings import (
    QWEN3_QUERY_INSTRUCTION,
    CachedEmbedder,
    ModelServerEmbedder,
)
from medical_chatbot.llm.adapters import (
    LLMIntentClassifier,
    LLMMedicalResponder,
    LLMRelevanceChecker,
    LLMSafetyTriageModel,
)
from medical_chatbot.llm.openai_compatible import OpenAICompatibleClient
from medical_chatbot.safety import KeywordSafetyRuleEngine, SafetyTriageService
from medical_chatbot.services import HospitalDirectory
from medical_chatbot.workflow import ChatWorkflow


logger = logging.getLogger(__name__)


def build_workflow(
    settings: Settings,
    *,
    directory: HospitalDirectory | None = None,
    transport: httpx.BaseTransport | None = None,
) -> ChatWorkflow:
    """Build the chat workflow against the configured model server.

    Passage embeddings are computed (or loaded from the cache) here, so the
    model server must be reachable at startup.
    """
    client = OpenAICompatibleClient(
        settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=settings.request_timeout,
        transport=transport,
    )
    passages = load_medical_knowledge(settings.knowledge_base_path).passages()

    query_instruction = (
        QWEN3_QUERY_INSTRUCTION
        if "qwen3-embedding" in settings.embedding_model.lower()
        else ""
    )
    embedder = CachedEmbedder(
        ModelServerEmbedder(
            client,
            settings.embedding_model,
            query_instruction=query_instruction,
        ),
        settings.cache_dir / "embeddings.json",
        namespace=settings.embedding_model,
    )
    retriever = HybridMedicalRetriever(
        BM25MedicalRetriever(passages),
        DenseMedicalRetriever(
            passages,
            embedder,
            min_similarity=settings.min_similarity,
        ),
    )

    triage_model = (
        LLMSafetyTriageModel(client, settings.chat_model)
        if settings.use_triage_model
        else None
    )
    return ChatWorkflow(
        classifier=LLMIntentClassifier(client, settings.chat_model),
        medical_retriever=retriever,
        medical_responder=LLMMedicalResponder(
            client,
            settings.chat_model,
            relevance=(
                LLMRelevanceChecker(client, settings.chat_model)
                if settings.use_relevance_check
                else None
            ),
        ),
        directory=directory or HospitalDirectory.from_json(settings.hospital_dataset_path),
        safety_triage=SafetyTriageService(
            KeywordSafetyRuleEngine.from_json(settings.safety_rules_path),
            triage_model,
        ),
    )


def create_production_app(
    settings: Settings | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
) -> FastAPI:
    """FastAPI app with the chat endpoint backed by the real models."""
    settings = settings or Settings.from_env()
    logger.info(
        "using model server %s (chat=%s, embeddings=%s)",
        settings.llm_base_url,
        settings.chat_model,
        settings.embedding_model,
    )
    directory = HospitalDirectory.from_json(settings.hospital_dataset_path)
    workflow = build_workflow(settings, directory=directory, transport=transport)
    return create_app(directory=directory, workflow=workflow)

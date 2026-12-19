"""Shared state carried between chatbot graph nodes."""

from typing import TypedDict

from medical_chatbot.chat import (
    ChatRequest,
    BookingDraft,
    ChatResponse,
    ConversationMessage,
    ConversationState,
    IntentResult,
)
from medical_chatbot.knowledge import RetrievedPassage
from medical_chatbot.safety import SafetyTriageResult


class ChatState(TypedDict, total=False):
    request: ChatRequest
    history: list[ConversationMessage]
    triage: SafetyTriageResult
    conversation: ConversationState
    booking_draft: BookingDraft
    intent_result: IntentResult
    retrieval_query: str
    passages: list[RetrievedPassage]
    response: ChatResponse
    declined_booking: bool


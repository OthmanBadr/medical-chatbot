"""Shared state carried between chatbot graph nodes."""

from typing import TypedDict

from medical_chatbot.chat import (
    ChatRequest,
    ChatResponse,
    ConversationMessage,
    IntentResult,
)
from medical_chatbot.knowledge import RetrievedPassage


class ChatState(TypedDict, total=False):
    request: ChatRequest
    history: list[ConversationMessage]
    intent_result: IntentResult
    passages: list[RetrievedPassage]
    response: ChatResponse


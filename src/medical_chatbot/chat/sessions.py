"""Conversation history interfaces and an in-memory implementation."""

from threading import RLock
from typing import Protocol

from pydantic import TypeAdapter

from medical_chatbot.chat.contracts import (
    ChatRole,
    ConversationMessage,
    ConversationState,
    NonEmptyText,
    SessionId,
)


session_id_adapter = TypeAdapter(SessionId)
content_adapter = TypeAdapter(NonEmptyText)


class SessionStore(Protocol):
    """Storage contract required by the future conversation workflow."""

    def append_message(
        self,
        session_id: str,
        role: ChatRole,
        content: str,
    ) -> ConversationMessage: ...

    def get_history(self, session_id: str) -> list[ConversationMessage]: ...

    def get_state(self, session_id: str) -> ConversationState: ...

    def save_state(self, session_id: str, state: ConversationState) -> None: ...

    def clear(self, session_id: str) -> None: ...


class InMemorySessionStore:
    """Thread-safe, process-local conversation history for development."""

    def __init__(self) -> None:
        self._sessions: dict[str, list[ConversationMessage]] = {}
        self._states: dict[str, ConversationState] = {}
        self._lock = RLock()

    def append_message(
        self,
        session_id: str,
        role: ChatRole,
        content: str,
    ) -> ConversationMessage:
        validated_session_id = session_id_adapter.validate_python(session_id)
        validated_content = content_adapter.validate_python(content)
        message = ConversationMessage(role=role, content=validated_content)

        with self._lock:
            self._sessions.setdefault(validated_session_id, []).append(message)

        return message

    def get_history(self, session_id: str) -> list[ConversationMessage]:
        validated_session_id = session_id_adapter.validate_python(session_id)
        with self._lock:
            return list(self._sessions.get(validated_session_id, []))

    def get_state(self, session_id: str) -> ConversationState:
        validated_session_id = session_id_adapter.validate_python(session_id)
        with self._lock:
            return self._states.get(validated_session_id, ConversationState())

    def save_state(self, session_id: str, state: ConversationState) -> None:
        validated_session_id = session_id_adapter.validate_python(session_id)
        with self._lock:
            self._states[validated_session_id] = state

    def clear(self, session_id: str) -> None:
        validated_session_id = session_id_adapter.validate_python(session_id)
        with self._lock:
            self._sessions.pop(validated_session_id, None)
            self._states.pop(validated_session_id, None)


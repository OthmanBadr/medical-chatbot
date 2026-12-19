import pytest
from pydantic import ValidationError

from medical_chatbot.chat import ChatRole, InMemorySessionStore


@pytest.fixture
def store() -> InMemorySessionStore:
    return InMemorySessionStore()


def test_unknown_session_has_empty_history(store: InMemorySessionStore) -> None:
    assert store.get_history("session_new") == []


def test_messages_are_returned_in_conversation_order(
    store: InMemorySessionStore,
) -> None:
    store.append_message("session_123", ChatRole.USER, "I have a headache")
    store.append_message(
        "session_123",
        ChatRole.ASSISTANT,
        "How long have you had the headache?",
    )
    store.append_message("session_123", ChatRole.USER, "For two days")

    history = store.get_history("session_123")

    assert [message.role for message in history] == [
        ChatRole.USER,
        ChatRole.ASSISTANT,
        ChatRole.USER,
    ]
    assert history[-1].content == "For two days"


def test_sessions_are_isolated(store: InMemorySessionStore) -> None:
    store.append_message("session_one", ChatRole.USER, "English message")
    store.append_message("session_two", ChatRole.USER, "رسالة عربية")

    assert store.get_history("session_one")[0].content == "English message"
    assert store.get_history("session_two")[0].content == "رسالة عربية"


def test_returned_history_list_cannot_modify_store(
    store: InMemorySessionStore,
) -> None:
    store.append_message("session_123", ChatRole.USER, "Original message")

    external_history = store.get_history("session_123")
    external_history.clear()

    assert len(store.get_history("session_123")) == 1


def test_blank_messages_are_rejected(store: InMemorySessionStore) -> None:
    with pytest.raises(ValidationError):
        store.append_message("session_123", ChatRole.USER, "   ")


def test_clear_removes_only_requested_session(
    store: InMemorySessionStore,
) -> None:
    store.append_message("session_one", ChatRole.USER, "First")
    store.append_message("session_two", ChatRole.USER, "Second")

    store.clear("session_one")

    assert store.get_history("session_one") == []
    assert len(store.get_history("session_two")) == 1


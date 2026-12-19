import pytest

from medical_chatbot.chat import ChatRole, ConversationMessage
from medical_chatbot.llm import QueryRewriter, RecentTurnsQueryRewriter


def message(role: ChatRole, content: str) -> ConversationMessage:
    return ConversationMessage(role=role, content=content)


def test_rewriter_satisfies_protocol() -> None:
    assert isinstance(RecentTurnsQueryRewriter(), QueryRewriter)


def test_first_turn_query_is_the_message() -> None:
    assert RecentTurnsQueryRewriter().rewrite("I have a headache", []) == (
        "I have a headache"
    )


def test_follow_up_includes_recent_user_turns_only() -> None:
    history = [
        message(ChatRole.USER, "I have a headache"),
        message(ChatRole.ASSISTANT, "Rest and drink fluids."),
    ]

    query = RecentTurnsQueryRewriter().rewrite("What about at night?", history)

    assert query == "I have a headache What about at night?"


def test_window_limits_how_many_turns_are_added() -> None:
    history = [
        message(ChatRole.USER, "first"),
        message(ChatRole.USER, "second"),
        message(ChatRole.USER, "third"),
    ]

    assert RecentTurnsQueryRewriter(window=1).rewrite("now", history) == "third now"
    assert RecentTurnsQueryRewriter(window=0).rewrite("now", history) == "now"


def test_negative_window_is_rejected() -> None:
    with pytest.raises(ValueError):
        RecentTurnsQueryRewriter(window=-1)

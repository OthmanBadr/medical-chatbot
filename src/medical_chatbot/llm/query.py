"""Deterministic baseline for turning follow-ups into searchable queries."""

from collections.abc import Sequence

from medical_chatbot.chat import ChatRole, ConversationMessage


class RecentTurnsQueryRewriter:
    """Prefix the current message with the user's most recent messages.

    "What should I do at night?" alone retrieves nothing; with the previous
    "I have a headache" it does. A language-model rewriter can replace this
    to produce a cleaner standalone question.
    """

    def __init__(self, window: int = 2) -> None:
        if window < 0:
            raise ValueError("window cannot be negative")
        self._window = window

    def rewrite(
        self,
        message: str,
        history: Sequence[ConversationMessage],
    ) -> str:
        if self._window == 0:
            return message
        previous = [
            item.content for item in history if item.role is ChatRole.USER
        ][-self._window :]
        return " ".join([*previous, message])

import json

import httpx
import pytest

from medical_chatbot.chat import ChatRole, ConversationMessage, Intent, Language
from medical_chatbot.llm import IntentClassifier
from medical_chatbot.llm.adapters import LLMIntentClassifier
from medical_chatbot.llm.openai_compatible import ModelOutputError, OpenAICompatibleClient


class RecordingServer:
    """Fake model server: returns canned replies and records each request."""

    def __init__(self, *replies: str) -> None:
        self._replies = list(replies)
        self.requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        content = self._replies.pop(0)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]},
        )

    def client(self) -> OpenAICompatibleClient:
        return OpenAICompatibleClient("http://model-server/v1", transport=httpx.MockTransport(self))


def intent_reply(intent: str, branch=None, specialty=None, doctor=None) -> str:
    return json.dumps(
        {
            "intent": intent,
            "branch_name": branch,
            "specialty_name": specialty,
            "doctor_name": doctor,
        },
        ensure_ascii=False,
    )


def test_intent_classifier_satisfies_the_protocol() -> None:
    classifier = LLMIntentClassifier(RecordingServer().client(), "qwen")

    assert isinstance(classifier, IntentClassifier)


def test_intent_classifier_returns_copied_names_and_detects_language() -> None:
    server = RecordingServer(
        intent_reply("book_appointment", branch="القاهرة", doctor="دكتورة سارة")
    )
    classifier = LLMIntentClassifier(server.client(), "qwen")

    result = classifier.classify("عايز أحجز مع دكتورة سارة في فرع القاهرة", [])

    assert result.intent is Intent.BOOK_APPOINTMENT
    assert result.language is Language.ARABIC
    assert result.branch_name == "القاهرة"
    assert result.doctor_name == "دكتورة سارة"
    assert result.specialty_name is None


def test_intent_classifier_asks_for_names_but_not_language() -> None:
    server = RecordingServer(intent_reply("list_doctors", "Riyadh", "cardiologists"))

    LLMIntentClassifier(server.client(), "qwen").classify(
        "Who are the cardiologists at the Riyadh branch?", []
    )

    schema = server.requests[0]["response_format"]["json_schema"]["schema"]
    assert set(schema["required"]) == {"intent", "branch_name", "specialty_name", "doctor_name"}
    assert "language" not in schema["properties"]


def test_intent_classifier_cleans_blank_and_spaced_names() -> None:
    server = RecordingServer(intent_reply("list_doctors", branch="  ", specialty=" heart   doctors "))

    result = LLMIntentClassifier(server.client(), "qwen").classify("heart doctors?", [])

    assert result.branch_name is None
    assert result.specialty_name == "heart doctors"


def test_intent_classifier_shows_history_separately_from_current_message() -> None:
    server = RecordingServer(intent_reply("book_appointment"))
    history = [
        ConversationMessage(role=ChatRole.USER, content="I have a headache"),
        ConversationMessage(role=ChatRole.ASSISTANT, content="Would you like to book?"),
    ]

    LLMIntentClassifier(server.client(), "qwen").classify("yes please", history)

    messages = server.requests[0]["messages"]
    assert messages[0]["role"] == "system"
    user_turn = messages[1]["content"]
    assert "Patient: I have a headache" in user_turn
    assert "Assistant: Would you like to book?" in user_turn
    assert user_turn.endswith("CURRENT message:\nyes please")


def test_intent_classifier_rejects_an_unknown_intent() -> None:
    server = RecordingServer(intent_reply("order_pizza"))

    with pytest.raises(ModelOutputError):
        LLMIntentClassifier(server.client(), "qwen").classify("pizza", [])

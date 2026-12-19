import json

import httpx
import pytest

from medical_chatbot.chat import ChatRole, ConversationMessage, Intent, Language
from medical_chatbot.chat import Urgency
from medical_chatbot.knowledge import RetrievedPassage
from medical_chatbot.llm import IntentClassifier, MedicalResponder
from medical_chatbot.llm.adapters import (
    LLMRelevanceChecker,
    LLMIntentClassifier,
    LLMMedicalResponder,
    LLMSafetyTriageModel,
)
from medical_chatbot.llm.openai_compatible import ModelOutputError, OpenAICompatibleClient
from medical_chatbot.safety import (
    KeywordSafetyRuleEngine,
    ModelTriageStatus,
    SafetyRule,
    SafetyTriageModel,
    SafetyTriageService,
    TriageLevel,
)


# A rule none of these messages trigger, so any escalation comes from the model.
UNRELATED_RULE = SafetyRule(
    id="seizure",
    level=TriageLevel.EMERGENCY,
    description="Seizure",
    required_groups=[{"en": ["seizure"], "ar": ["تشنج"]}],
    source_url="https://example.org/seizure",
)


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


def triage_reply(level: str, warning=(), negated=(), reason="test reason") -> str:
    return json.dumps(
        {
            "level": level,
            "warning_signs": list(warning),
            "negated_signs": list(negated),
            "reason": reason,
        },
        ensure_ascii=False,
    )


def test_triage_model_satisfies_the_protocol() -> None:
    model = LLMSafetyTriageModel(RecordingServer().client(), "qwen")

    assert isinstance(model, SafetyTriageModel)


def test_triage_model_returns_the_assessed_level_and_signs() -> None:
    server = RecordingServer(
        triage_reply("emergency", ["someone sitting on my chest", "can't catch my breath"])
    )

    result = LLMSafetyTriageModel(server.client(), "qwen").assess(
        "It feels like someone is sitting on my chest and I can't catch my breath", []
    )

    assert result.level is TriageLevel.EMERGENCY
    assert result.warning_signs == ["someone sitting on my chest", "can't catch my breath"]


def test_triage_model_drops_blank_signs_and_fills_a_blank_reason() -> None:
    server = RecordingServer(triage_reply("clear", ["", " "], ["chest pain"], reason=" "))

    result = LLMSafetyTriageModel(server.client(), "qwen").assess(
        "I don't have chest pain", []
    )

    assert result.warning_signs == []
    assert result.negated_signs == ["chest pain"]
    assert result.reason == "no reason given"


def test_model_escalation_reaches_the_final_triage_decision() -> None:
    server = RecordingServer(triage_reply("emergency", ["حاسس إن صدري مقفول"]))
    service = SafetyTriageService(
        KeywordSafetyRuleEngine([UNRELATED_RULE]),
        LLMSafetyTriageModel(server.client(), "qwen"),
    )

    result = service.evaluate("حاسس إن صدري مقفول ومش عارف آخد نفسي", [])

    assert result.level is TriageLevel.EMERGENCY
    assert result.model_status is ModelTriageStatus.COMPLETED


def test_invalid_triage_output_falls_back_to_the_rules() -> None:
    server = RecordingServer('{"level": "panic"}')
    service = SafetyTriageService(
        KeywordSafetyRuleEngine([UNRELATED_RULE]),
        LLMSafetyTriageModel(server.client(), "qwen"),
    )

    result = service.evaluate("I feel fine", [])

    assert result.level is TriageLevel.CLEAR
    assert result.model_status is ModelTriageStatus.FAILED


MIGRAINE = RetrievedPassage(
    id="migraine_en",
    language=Language.ENGLISH,
    topic="Migraine",
    keywords=["migraine"],
    content="Migraine causes throbbing pain and sensitivity to light.",
    recommended_specialty_id="specialty_neurology",
)
FEVER_AR = RetrievedPassage(
    id="fever_child_ar",
    language=Language.ARABIC,
    topic="الحمى عند الأطفال",
    keywords=["حمى"],
    content="الحمى شائعة عند الأطفال.",
    recommended_specialty_id="specialty_pediatrics",
)


def test_medical_responder_satisfies_the_protocol() -> None:
    responder = LLMMedicalResponder(RecordingServer().client(), "qwen")

    assert isinstance(responder, MedicalResponder)


def test_medical_responder_grounds_a_plain_text_answer_in_the_passages() -> None:
    server = RecordingServer(
        "Throbbing pain with light sensitivity can be associated with migraine."
    )

    response = LLMMedicalResponder(server.client(), "qwen").generate(
        "Throbbing headache and light hurts", [], [MIGRAINE]
    )

    assert response.answer.startswith("Throbbing pain")
    assert response.language is Language.ENGLISH
    assert response.urgency is Urgency.ROUTINE  # triage raises it when needed
    assert response.suggested_specialty_id == "specialty_neurology"
    assert response.sources == ["migraine_en"]
    request = server.requests[0]
    assert "response_format" not in request
    user_turn = request["messages"][1]["content"]
    assert "[migraine_en] topic: Migraine; specialty: specialty_neurology" in user_turn
    assert "Migraine causes throbbing pain" in user_turn


def test_medical_responder_asks_for_the_language_of_the_message() -> None:
    server = RecordingServer("الحمى شائعة عند الأطفال.")

    response = LLMMedicalResponder(server.client(), "qwen").generate(
        "ابني عنده سخونية", [], [FEVER_AR]
    )

    assert response.language is Language.ARABIC
    assert "Write in Arabic" in server.requests[0]["messages"][0]["content"]


def test_medical_responder_takes_the_specialty_from_the_first_passage_with_one() -> None:
    no_specialty = MIGRAINE.model_copy(update={"id": "general_en", "recommended_specialty_id": None})
    server = RecordingServer("Answer.")

    response = LLMMedicalResponder(server.client(), "qwen").generate(
        "headache", [], [no_specialty, MIGRAINE]
    )

    assert response.suggested_specialty_id == "specialty_neurology"
    assert response.sources == ["general_en", "migraine_en"]


def test_medical_responder_rejects_an_empty_answer() -> None:
    server = RecordingServer("   ")

    with pytest.raises(ModelOutputError):
        LLMMedicalResponder(server.client(), "qwen").generate("headache", [], [MIGRAINE])


def test_medical_responder_refuses_to_answer_without_context() -> None:
    with pytest.raises(ValueError, match="context"):
        LLMMedicalResponder(RecordingServer().client(), "qwen").generate("headache", [], [])


HEARTBURN = RetrievedPassage(
    id="heartburn_en",
    language=Language.ENGLISH,
    topic="Heartburn",
    keywords=["heartburn", "acid reflux"],
    content="Heartburn is a burning feeling behind the breastbone after meals.",
    recommended_specialty_id="specialty_gastroenterology",
)


def relevance_reply(*ids: str) -> str:
    return json.dumps({"matching_passage_ids": list(ids)})


def test_relevance_checker_keeps_chosen_passages_in_search_order() -> None:
    server = RecordingServer(relevance_reply("migraine_en", "made_up_id"))

    kept = LLMRelevanceChecker(server.client(), "qwen").select(
        "throbbing headache", [], [HEARTBURN, MIGRAINE]
    )

    assert [passage.id for passage in kept] == ["migraine_en"]
    request = server.requests[0]
    assert request["response_format"]["json_schema"]["name"] == "_PassageRelevance"
    user_turn = request["messages"][1]["content"]
    assert "[heartburn_en] Heartburn (also called: heartburn, acid reflux)" in user_turn


def test_responder_answers_only_from_relevant_passages() -> None:
    server = RecordingServer(relevance_reply("migraine_en"), "Rest in a dark room.")
    responder = LLMMedicalResponder(
        server.client(), "qwen", relevance=LLMRelevanceChecker(server.client(), "qwen")
    )

    response = responder.generate("throbbing headache", [], [HEARTBURN, MIGRAINE])

    assert response.sources == ["migraine_en"]
    assert response.suggested_specialty_id == "specialty_neurology"
    answer_request = server.requests[1]["messages"][1]["content"]
    assert "heartburn_en" not in answer_request


def test_responder_signals_no_guidance_when_nothing_is_relevant() -> None:
    from medical_chatbot.llm import NoMatchingGuidance

    server = RecordingServer(relevance_reply())
    responder = LLMMedicalResponder(
        server.client(), "qwen", relevance=LLMRelevanceChecker(server.client(), "qwen")
    )

    with pytest.raises(NoMatchingGuidance):
        responder.generate("I burned my hand on the stove", [], [HEARTBURN])
    assert len(server.requests) == 1  # no answer was generated


def test_responder_uses_all_passages_if_the_relevance_check_fails() -> None:
    server = RecordingServer("not json at all", "Rest in a dark room.")
    responder = LLMMedicalResponder(
        server.client(), "qwen", relevance=LLMRelevanceChecker(server.client(), "qwen")
    )

    response = responder.generate("throbbing headache", [], [HEARTBURN, MIGRAINE])

    assert response.sources == ["heartburn_en", "migraine_en"]

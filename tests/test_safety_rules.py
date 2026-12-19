from pathlib import Path

import pytest
from pydantic import ValidationError

from medical_chatbot.chat import ChatRole, ConversationMessage
from medical_chatbot.safety import (
    KeywordSafetyRuleEngine,
    SafetyRuleSet,
    TriageLevel,
)


SAFETY_RULES_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "knowledge_base"
    / "safety_rules.json"
)


@pytest.fixture(scope="module")
def engine() -> KeywordSafetyRuleEngine:
    return KeywordSafetyRuleEngine.from_json(SAFETY_RULES_PATH)


def user(content: str) -> ConversationMessage:
    return ConversationMessage(role=ChatRole.USER, content=content)


def assistant(content: str) -> ConversationMessage:
    return ConversationMessage(role=ChatRole.ASSISTANT, content=content)


def test_english_chest_pain_with_breathing_difficulty_is_emergency(
    engine: KeywordSafetyRuleEngine,
) -> None:
    result = engine.evaluate("I have chest pain and difficulty breathing", [])

    assert result.level is TriageLevel.EMERGENCY
    assert result.matched_rule_ids[0] == "chest_pain_with_breathing_difficulty"


def test_arabic_task_sample_is_emergency(engine: KeywordSafetyRuleEngine) -> None:
    result = engine.evaluate(
        "عندي ألم في الصدر من الصباح وأحس بضيق في التنفس",
        [],
    )

    assert result.level is TriageLevel.EMERGENCY
    assert "chest_pain_with_breathing_difficulty" in result.matched_rule_ids


def test_one_symptom_alone_does_not_form_combined_rule(
    engine: KeywordSafetyRuleEngine,
) -> None:
    result = engine.evaluate("I have had chest pain since this morning", [])

    assert result.level is TriageLevel.URGENT
    assert result.matched_rule_ids == ["chest_pain"]


def test_routine_task_sample_is_clear(engine: KeywordSafetyRuleEngine) -> None:
    result = engine.evaluate(
        "I've been having a severe headache and fever for two days, "
        "what should I do?",
        [],
    )

    assert result.level is TriageLevel.CLEAR
    assert result.matched_rule_ids == []


@pytest.mark.parametrize(
    "message",
    [
        "I do not have chest pain",
        "I don't have chest pain or shortness of breath",
        "No chest pain, no difficulty breathing",
        "ما عندي ألم في الصدر",
        "ليس لدي ضيق في التنفس",
    ],
)
def test_negated_symptoms_do_not_trigger(
    engine: KeywordSafetyRuleEngine,
    message: str,
) -> None:
    assert engine.evaluate(message, []).level is TriageLevel.CLEAR


def test_negation_does_not_cross_clause_boundary(
    engine: KeywordSafetyRuleEngine,
) -> None:
    result = engine.evaluate(
        "I don't have a fever, but I have chest pain and I can't breathe",
        [],
    )

    assert result.level is TriageLevel.EMERGENCY


def test_negation_inside_a_term_is_not_treated_as_negation(
    engine: KeywordSafetyRuleEngine,
) -> None:
    assert engine.evaluate("I can't breathe", []).level is TriageLevel.EMERGENCY
    assert engine.evaluate("The bleeding won't stop", []).level is (
        TriageLevel.EMERGENCY
    )


def test_symptoms_combine_across_recent_user_turns(
    engine: KeywordSafetyRuleEngine,
) -> None:
    history = [
        user("I have pain in my chest"),
        assistant("Are you having any other symptoms?"),
    ]

    result = engine.evaluate("I'm also struggling to breathe", history)

    assert result.level is TriageLevel.EMERGENCY
    assert "chest_pain_with_breathing_difficulty" in result.matched_rule_ids


def test_assistant_messages_are_never_treated_as_symptoms(
    engine: KeywordSafetyRuleEngine,
) -> None:
    history = [
        user("I have a cough"),
        assistant("Do you have chest pain or shortness of breath?"),
    ]

    result = engine.evaluate("Just a mild cough", history)

    assert result.level is TriageLevel.CLEAR


def test_history_window_limits_how_far_back_rules_look() -> None:
    engine = KeywordSafetyRuleEngine.from_json(SAFETY_RULES_PATH, history_window=1)
    history = [user("I have chest pain"), user("It started yesterday")]

    result = engine.evaluate("I have a sore throat", history)

    assert result.level is TriageLevel.CLEAR


def test_arabic_spelling_variants_are_normalized(
    engine: KeywordSafetyRuleEngine,
) -> None:
    # Alef without hamza and tatweel should still match "أغمي علي".
    assert engine.evaluate("اغمـي علي اليوم", []).level is TriageLevel.EMERGENCY


def test_rule_set_rejects_clear_level_and_duplicate_ids() -> None:
    rule = {
        "id": "test_rule",
        "level": "clear",
        "description": "Invalid",
        "required_groups": [{"en": ["x"], "ar": ["س"]}],
        "source_url": "https://example.com",
    }
    with pytest.raises(ValidationError):
        SafetyRuleSet.model_validate({"rules": [rule]})

    rule["level"] = "urgent"
    with pytest.raises(ValidationError):
        SafetyRuleSet.model_validate({"rules": [rule, rule]})


def test_every_rule_group_is_bilingual() -> None:
    rule = {
        "id": "test_rule",
        "level": "urgent",
        "description": "Missing Arabic",
        "required_groups": [{"en": ["x"], "ar": []}],
        "source_url": "https://example.com",
    }
    with pytest.raises(ValidationError):
        SafetyRuleSet.model_validate({"rules": [rule]})

from medical_chatbot.chat import Language
from medical_chatbot.safety import (
    ModelTriageResult,
    ModelTriageStatus,
    RuleTriageResult,
    SafetyTriageService,
    TriageLevel,
)


class FixedRuleEngine:
    def __init__(self, level: TriageLevel, rule_ids: list[str] | None = None):
        self._result = RuleTriageResult(level=level, matched_rule_ids=rule_ids or [])

    def evaluate(self, message, history) -> RuleTriageResult:
        del message, history
        return self._result


class FixedModel:
    def __init__(self, result) -> None:
        self._result = result

    def assess(self, message, history):
        del message, history
        return self._result


class FailingModel:
    def assess(self, message, history):
        raise TimeoutError("model timed out")


def model_result(level: TriageLevel) -> ModelTriageResult:
    return ModelTriageResult(
        level=level,
        warning_signs=["chest discomfort"] if level is not TriageLevel.CLEAR else [],
        reason="test",
    )


def test_rules_only_when_no_model_is_configured() -> None:
    service = SafetyTriageService(FixedRuleEngine(TriageLevel.URGENT, ["chest_pain"]))

    result = service.evaluate("I have chest pain", [])

    assert result.level is TriageLevel.URGENT
    assert result.matched_rule_ids == ["chest_pain"]
    assert result.model_status is ModelTriageStatus.NOT_CONFIGURED
    assert result.language is Language.ENGLISH


def test_model_can_escalate_what_rules_missed() -> None:
    service = SafetyTriageService(
        FixedRuleEngine(TriageLevel.CLEAR),
        FixedModel(model_result(TriageLevel.EMERGENCY)),
    )

    result = service.evaluate(
        "It feels like someone is sitting on my chest",
        [],
    )

    assert result.level is TriageLevel.EMERGENCY
    assert result.model_status is ModelTriageStatus.COMPLETED
    assert result.model_warning_signs == ["chest discomfort"]


def test_model_cannot_downgrade_a_rule_emergency() -> None:
    service = SafetyTriageService(
        FixedRuleEngine(TriageLevel.EMERGENCY, ["seizure"]),
        FixedModel(model_result(TriageLevel.CLEAR)),
    )

    assert service.evaluate("He is having a seizure", []).level is (
        TriageLevel.EMERGENCY
    )


def test_model_failure_falls_back_to_rules() -> None:
    service = SafetyTriageService(
        FixedRuleEngine(TriageLevel.URGENT, ["chest_pain"]),
        FailingModel(),
    )

    result = service.evaluate("I have chest pain", [])

    assert result.level is TriageLevel.URGENT
    assert result.model_status is ModelTriageStatus.FAILED


def test_invalid_model_output_is_treated_as_failure() -> None:
    service = SafetyTriageService(
        FixedRuleEngine(TriageLevel.CLEAR),
        FixedModel({"level": "probably_fine", "reason": "?"}),
    )

    result = service.evaluate("hello", [])

    assert result.level is TriageLevel.CLEAR
    assert result.model_status is ModelTriageStatus.FAILED


def test_language_is_detected_from_the_message() -> None:
    service = SafetyTriageService(FixedRuleEngine(TriageLevel.CLEAR))

    assert service.evaluate("عندي صداع", []).language is Language.ARABIC

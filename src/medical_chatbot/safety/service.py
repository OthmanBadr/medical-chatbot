"""Safety policy combining deterministic rules with a model assessment."""

import logging
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from medical_chatbot.chat import ConversationMessage
from medical_chatbot.safety.contracts import (
    ModelTriageResult,
    ModelTriageStatus,
    RuleTriageResult,
    SafetyTriageResult,
    most_severe,
)
from medical_chatbot.safety.text import detect_language


logger = logging.getLogger(__name__)


@runtime_checkable
class SafetyRuleEngine(Protocol):
    """Deterministic warning-sign detection."""

    def evaluate(
        self,
        message: str,
        history: Sequence[ConversationMessage],
    ) -> RuleTriageResult: ...


@runtime_checkable
class SafetyTriageModel(Protocol):
    """Language-model assessment for phrasing the rules cannot recognize."""

    def assess(
        self,
        message: str,
        history: Sequence[ConversationMessage],
    ) -> ModelTriageResult: ...


class SafetyTriageService:
    """Apply the safety policy: the model may escalate but never downgrade.

    Rules always run. If the model is missing, fails, or returns invalid
    output, the rule result stands on its own.
    """

    def __init__(
        self,
        rule_engine: SafetyRuleEngine,
        model: SafetyTriageModel | None = None,
    ) -> None:
        self._rule_engine = rule_engine
        self._model = model

    def evaluate(
        self,
        message: str,
        history: Sequence[ConversationMessage],
    ) -> SafetyTriageResult:
        rule_result = self._rule_engine.evaluate(message, history)
        model_result, model_status = self._assess_with_model(message, history)

        levels = [rule_result.level]
        if model_result is not None:
            levels.append(model_result.level)

        return SafetyTriageResult(
            level=most_severe(*levels),
            language=detect_language(message),
            matched_rule_ids=rule_result.matched_rule_ids,
            model_status=model_status,
            model_warning_signs=model_result.warning_signs if model_result else [],
        )

    def _assess_with_model(
        self,
        message: str,
        history: Sequence[ConversationMessage],
    ) -> tuple[ModelTriageResult | None, ModelTriageStatus]:
        if self._model is None:
            return None, ModelTriageStatus.NOT_CONFIGURED
        try:
            raw_result = self._model.assess(message, history)
            # Re-validate: model adapters may hand back loosely typed output.
            result = ModelTriageResult.model_validate(
                raw_result.model_dump()
                if isinstance(raw_result, ModelTriageResult)
                else raw_result
            )
        except Exception:
            logger.warning(
                "safety triage model failed; using rule result only",
                exc_info=True,
            )
            return None, ModelTriageStatus.FAILED
        return result, ModelTriageStatus.COMPLETED

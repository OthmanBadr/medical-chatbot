"""Validated safety rules and triage results."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

from medical_chatbot.chat import Language
from medical_chatbot.chat.contracts import NonEmptyText
from medical_chatbot.domain.models import EntityId


class TriageLevel(StrEnum):
    CLEAR = "clear"
    URGENT = "urgent"
    EMERGENCY = "emergency"


_SEVERITY = {
    TriageLevel.CLEAR: 0,
    TriageLevel.URGENT: 1,
    TriageLevel.EMERGENCY: 2,
}


def severity(level: TriageLevel) -> int:
    """Return a comparable rank where a higher number is more severe."""
    return _SEVERITY[level]


def most_severe(*levels: TriageLevel) -> TriageLevel:
    """Combine levels so that a more severe result can never be downgraded."""
    return max(levels, key=severity, default=TriageLevel.CLEAR)


class SafetyModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SafetyTerms(SafetyModel):
    """Equivalent English and Arabic phrases for one warning sign."""

    en: list[NonEmptyText] = Field(min_length=1)
    ar: list[NonEmptyText] = Field(min_length=1)


class SafetyRule(SafetyModel):
    """A warning pattern: every required group must be present to match."""

    id: EntityId
    level: TriageLevel
    description: NonEmptyText
    required_groups: list[SafetyTerms] = Field(min_length=1)
    source_url: NonEmptyText

    @field_validator("level")
    @classmethod
    def reject_clear_level(cls, level: TriageLevel) -> TriageLevel:
        if level is TriageLevel.CLEAR:
            raise ValueError("a safety rule must escalate to urgent or emergency")
        return level


class SafetyRuleSet(SafetyModel):
    rules: list[SafetyRule] = Field(min_length=1)

    @field_validator("rules")
    @classmethod
    def require_unique_ids(cls, rules: list[SafetyRule]) -> list[SafetyRule]:
        ids = [rule.id for rule in rules]
        if len(ids) != len(set(ids)):
            raise ValueError("safety rule ids must be unique")
        return rules


class RuleTriageResult(SafetyModel):
    """Outcome of the deterministic rule layer."""

    level: TriageLevel
    matched_rule_ids: list[str] = Field(default_factory=list)


class ModelTriageResult(SafetyModel):
    """Structured assessment a language model must return for triage."""

    level: TriageLevel
    warning_signs: list[NonEmptyText] = Field(default_factory=list)
    negated_signs: list[NonEmptyText] = Field(default_factory=list)
    reason: NonEmptyText


class ModelTriageStatus(StrEnum):
    NOT_CONFIGURED = "not_configured"
    COMPLETED = "completed"
    FAILED = "failed"


class SafetyTriageResult(SafetyModel):
    """Final triage decision after the safety policy combines both layers."""

    level: TriageLevel
    language: Language
    matched_rule_ids: list[str] = Field(default_factory=list)
    model_status: ModelTriageStatus
    model_warning_signs: list[str] = Field(default_factory=list)

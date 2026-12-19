"""Deterministic, negation-aware matching of emergency warning signs."""

import json
from collections.abc import Sequence
from pathlib import Path

from medical_chatbot.chat import ChatRole, ConversationMessage
from medical_chatbot.safety.contracts import (
    RuleTriageResult,
    SafetyRule,
    SafetyRuleSet,
    most_severe,
    severity,
)
from medical_chatbot.safety.text import find_phrase, split_clauses, tokenize


NEGATION_CUES = (
    "no", "not", "without", "never", "denies",
    "لا", "ليس", "ليست", "لست", "لم", "لن", "مش", "مفيش", "مافيش",
    "بدون", "دون", "ما عندي", "ماعندي", "ما في", "مافي", "ما فيه",
)


class KeywordSafetyRuleEngine:
    """Match bilingual warning-sign rules against the user's recent messages.

    Only user messages are inspected: an assistant asking "do you have chest
    pain?" must never be read as the patient reporting chest pain.
    """

    def __init__(
        self,
        rules: Sequence[SafetyRule],
        *,
        history_window: int = 3,
        negation_window: int = 5,
    ) -> None:
        if history_window < 0:
            raise ValueError("history_window cannot be negative")
        if negation_window < 1:
            raise ValueError("negation_window must be at least 1")

        self._rules = [
            (
                rule,
                [
                    [tokenize(term) for term in (*group.en, *group.ar)]
                    for group in rule.required_groups
                ],
            )
            for rule in rules
        ]
        self._history_window = history_window
        self._negation_window = negation_window
        self._negation_cues = [tokenize(cue) for cue in NEGATION_CUES]

    @classmethod
    def from_json(cls, path: str | Path, **kwargs) -> "KeywordSafetyRuleEngine":
        rules_path = Path(path)
        try:
            raw_data = json.loads(rules_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"invalid JSON in safety rules '{rules_path}': {exc.msg}"
            ) from exc
        return cls(SafetyRuleSet.model_validate(raw_data).rules, **kwargs)

    def evaluate(
        self,
        message: str,
        history: Sequence[ConversationMessage],
    ) -> RuleTriageResult:
        clauses = [
            clause
            for text in (*self._recent_user_messages(history), message)
            for clause in split_clauses(text)
        ]

        matched = [
            rule
            for rule, groups in self._rules
            if all(self._group_present(terms, clauses) for terms in groups)
        ]
        matched.sort(key=lambda rule: (-severity(rule.level), rule.id))
        return RuleTriageResult(
            level=most_severe(*(rule.level for rule in matched)),
            matched_rule_ids=[rule.id for rule in matched],
        )

    def _recent_user_messages(
        self,
        history: Sequence[ConversationMessage],
    ) -> list[str]:
        if self._history_window == 0:
            return []
        user_messages = [
            message.content for message in history if message.role is ChatRole.USER
        ]
        return user_messages[-self._history_window :]

    def _group_present(
        self,
        terms: list[tuple[str, ...]],
        clauses: list[tuple[str, ...]],
    ) -> bool:
        return any(
            not self._is_negated(clause, start)
            for clause in clauses
            for term in terms
            for start in find_phrase(clause, term)
        )

    def _is_negated(self, clause: tuple[str, ...], start: int) -> bool:
        preceding = clause[max(0, start - self._negation_window) : start]
        return any(find_phrase(preceding, cue) for cue in self._negation_cues)

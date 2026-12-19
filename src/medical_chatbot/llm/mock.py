"""Deterministic development doubles for language-model capabilities."""

import re
from collections.abc import Sequence

from medical_chatbot.chat import (
    ConversationMessage,
    Intent,
    IntentResult,
    Language,
    MedicalResponse,
    Urgency,
)
from medical_chatbot.knowledge import RetrievedPassage


ARABIC_CHARACTER = re.compile(r"[\u0600-\u06ff]")

BRANCH_NAMES = {
    "cairo": "Cairo",
    "القاهرة": "القاهرة",
    "alexandria": "Alexandria",
    "الإسكندرية": "الإسكندرية",
    "riyadh": "Riyadh",
    "الرياض": "الرياض",
}

SPECIALTY_NAMES = {
    "cardiology": "Cardiology",
    "cardiologist": "Cardiology",
    "القلب": "طب القلب",
    "neurology": "Neurology",
    "neurologist": "Neurology",
    "الأعصاب": "طب الأعصاب",
    "dermatology": "Dermatology",
    "الجلدية": "الأمراض الجلدية",
}

SMALL_TALK_OPENERS = {
    "hi", "hello", "hey", "thanks", "thank", "good", "bye", "goodbye",
    "مرحبا", "مرحباً", "أهلا", "اهلا", "السلام", "شكرا", "شكراً", "صباح", "مساء",
}

DOCTOR_NAMES = {
    "sarah": "Dr. Sarah",
    "سارة": "د. سارة",
    "layla": "Dr. Layla",
    "ليلى": "د. ليلى",
}


class MockIntentClassifier:
    """Classify a small set of demonstration phrases without model inference."""

    def classify(
        self,
        message: str,
        history: Sequence[ConversationMessage],
    ) -> IntentResult:
        del history  # The real adapter will include history in its model prompt.
        normalized = " ".join(message.casefold().split())
        language = (
            Language.ARABIC
            if ARABIC_CHARACTER.search(message)
            else Language.ENGLISH
        )

        intent = self._detect_intent(normalized)
        return IntentResult(
            intent=intent,
            language=language,
            branch_name=self._extract(normalized, BRANCH_NAMES),
            specialty_name=self._extract(normalized, SPECIALTY_NAMES),
            doctor_name=self._extract(normalized, DOCTOR_NAMES),
        )

    @staticmethod
    def _detect_intent(message: str) -> Intent:
        if any(term in message for term in ("book", "appointment", "احجز", "موعد")):
            return Intent.BOOK_APPOINTMENT
        if any(term in message for term in ("specialties", "specializations", "تخصصات")):
            return Intent.LIST_SPECIALTIES
        if any(term in message for term in ("branches", "فروع")):
            return Intent.LIST_BRANCHES
        if any(
            term in message
            for term in (
                "doctor",
                "doctors",
                "cardiologist",
                "neurologist",
                "دكتور",
                "طبيب",
                "أطباء",
            )
        ):
            return Intent.LIST_DOCTORS
        words = message.replace(",", " ").replace("!", " ").split()
        if words and words[0] in SMALL_TALK_OPENERS and len(words) <= 4:
            return Intent.SMALL_TALK
        return Intent.MEDICAL_QUESTION

    @staticmethod
    def _extract(message: str, candidates: dict[str, str]) -> str | None:
        return next(
            (display_name for term, display_name in candidates.items() if term in message),
            None,
        )


class MockMedicalResponder:
    """Return predictable grounded responses for workflow tests."""

    def generate(
        self,
        message: str,
        history: Sequence[ConversationMessage],
        context: Sequence[RetrievedPassage],
    ) -> MedicalResponse:
        del history
        if not context:
            raise ValueError("medical response generation requires retrieved context")

        language = (
            Language.ARABIC
            if ARABIC_CHARACTER.search(message)
            else Language.ENGLISH
        )
        source_ids = [passage.id for passage in context]

        if language is Language.ARABIC:
            answer = (
                "هذه إجابة تجريبية مبنية على المعلومات الطبية المسترجعة. "
                "لا تُعد تشخيصًا، ويُنصح بمراجعة طبيب إذا استمرت الأعراض."
            )
        else:
            answer = (
                "This is a test response grounded in the retrieved medical "
                "information. It is not a diagnosis; consult a doctor if "
                "symptoms persist."
            )

        return MedicalResponse(
            language=language,
            answer=answer,
            urgency=Urgency.ROUTINE,
            suggested_specialty_id="specialty_general_medicine",
            sources=source_ids,
        )


from pathlib import Path

import pytest

from medical_chatbot.chat import (
    ActionName,
    ActionResponse,
    ActionStatus,
    BookingDraft,
    ChatRequest,
    ConversationState,
    InMemorySessionStore,
    Intent,
    IntentResult,
    Language,
    MedicalResponse,
    MessageResponse,
    Urgency,
)
from medical_chatbot.knowledge import MockMedicalRetriever, RetrievedPassage
from medical_chatbot.llm import MockIntentClassifier, MockMedicalResponder
from medical_chatbot.services import HospitalDirectory
from medical_chatbot.safety import KeywordSafetyRuleEngine, SafetyTriageService
from medical_chatbot.workflow import ChatWorkflow


DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "hospital"
    / "hospital_dataset.json"
)
SAFETY_RULES_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "knowledge_base"
    / "safety_rules.json"
)


def build_workflow(*, passages: list[RetrievedPassage] | None = None):
    store = InMemorySessionStore()
    workflow = ChatWorkflow(
        classifier=MockIntentClassifier(),
        medical_retriever=MockMedicalRetriever(passages or []),
        medical_responder=MockMedicalResponder(),
        directory=HospitalDirectory.from_json(DATASET_PATH),
        safety_triage=SafetyTriageService(
            KeywordSafetyRuleEngine.from_json(SAFETY_RULES_PATH)
        ),
        session_store=store,
    )
    return workflow, store


def test_action_path_lists_riyadh_cardiologists() -> None:
    workflow, _ = build_workflow()

    response = workflow.invoke(
        ChatRequest(
            session_id="session_riyadh",
            message="Who are the cardiologists at the Riyadh branch?",
        )
    )

    assert isinstance(response, ActionResponse)
    assert response.status is ActionStatus.READY
    assert response.data is not None
    assert [doctor.id for doctor in response.data.doctors] == [
        "doctor_layla_nasser"
    ]


def test_booking_missing_branch_returns_clarification() -> None:
    workflow, _ = build_workflow()

    response = workflow.invoke(
        ChatRequest(
            session_id="session_booking",
            message="Book an appointment with Dr. Sarah",
        )
    )

    assert isinstance(response, ActionResponse)
    assert response.status is ActionStatus.NEEDS_CLARIFICATION
    assert response.missing_fields == ["branch"]


def test_booking_path_returns_verified_structured_data() -> None:
    workflow, _ = build_workflow()

    response = workflow.invoke(
        ChatRequest(
            session_id="session_booking_ready",
            message="Book an appointment with Dr. Sarah at the Cairo branch",
        )
    )

    assert isinstance(response, ActionResponse)
    assert response.status is ActionStatus.READY
    assert response.data is not None
    assert response.data.doctor.id == "doctor_sarah_hassan"
    assert response.data.branch.id == "branch_cairo"
    assert response.data.specialty.id == "specialty_neurology"


def test_specialty_listing_path_uses_resolved_branch() -> None:
    workflow, _ = build_workflow()

    response = workflow.invoke(
        ChatRequest(
            session_id="session_specialties",
            message="What specializations are available at Alexandria?",
        )
    )

    assert isinstance(response, ActionResponse)
    assert response.status is ActionStatus.READY
    assert response.data is not None
    assert response.data.branch.id == "branch_alexandria"
    assert all(
        specialty.id != "specialty_gastroenterology"
        for specialty in response.data.specialties
    )


def test_medical_path_retrieves_generates_and_saves_history() -> None:
    passage = RetrievedPassage(
        id="test_headache_en",
        language=Language.ENGLISH,
        topic="headache",
        content="Test-only placeholder context.",
        keywords=["headache"],
    )
    workflow, store = build_workflow(passages=[passage])

    response = workflow.invoke(
        ChatRequest(
            session_id="session_medical",
            message="I have a headache",
        )
    )

    assert isinstance(response, MedicalResponse)
    assert response.sources == ["test_headache_en"]
    history = store.get_history("session_medical")
    assert len(history) == 2
    assert history[0].content == "I have a headache"
    assert history[1].content == response.answer


def test_medical_path_without_context_returns_safe_limitation() -> None:
    workflow, _ = build_workflow()

    response = workflow.invoke(
        ChatRequest(
            session_id="session_no_context",
            message="I have an unfamiliar symptom",
        )
    )

    assert isinstance(response, MedicalResponse)
    assert response.sources == []
    assert "approved medical information" in response.answer


class RecordingClassifier:
    def __init__(self) -> None:
        self.history_lengths: list[int] = []

    def classify(self, message, history) -> IntentResult:
        del message
        self.history_lengths.append(len(history))
        return IntentResult(
            intent=Intent.LIST_BRANCHES,
            language=Language.ENGLISH,
        )


def test_follow_up_turn_receives_previous_session_history() -> None:
    classifier = RecordingClassifier()
    store = InMemorySessionStore()
    workflow = ChatWorkflow(
        classifier=classifier,
        medical_retriever=MockMedicalRetriever([]),
        medical_responder=MockMedicalResponder(),
        directory=HospitalDirectory.from_json(DATASET_PATH),
        safety_triage=SafetyTriageService(
            KeywordSafetyRuleEngine.from_json(SAFETY_RULES_PATH)
        ),
        session_store=store,
    )

    workflow.invoke(ChatRequest(session_id="session_123", message="First"))
    workflow.invoke(ChatRequest(session_id="session_123", message="Second"))

    assert classifier.history_lengths == [0, 2]



class RecordingRetriever(MockMedicalRetriever):
    def __init__(self, passages: list[RetrievedPassage]) -> None:
        super().__init__(passages)
        self.calls = 0

    def retrieve(self, query, language, limit=3):
        self.calls += 1
        return super().retrieve(query, language, limit)


def test_emergency_bypasses_classification_and_retrieval() -> None:
    classifier = RecordingClassifier()
    retriever = RecordingRetriever([])
    store = InMemorySessionStore()
    workflow = ChatWorkflow(
        classifier=classifier,
        medical_retriever=retriever,
        medical_responder=MockMedicalResponder(),
        directory=HospitalDirectory.from_json(DATASET_PATH),
        safety_triage=SafetyTriageService(
            KeywordSafetyRuleEngine.from_json(SAFETY_RULES_PATH)
        ),
        session_store=store,
    )

    response = workflow.invoke(
        ChatRequest(
            session_id="session_emergency",
            message="I want to book a cardiologist, I have chest pain and can't breathe",
        )
    )

    assert isinstance(response, MedicalResponse)
    assert response.urgency is Urgency.EMERGENCY
    assert response.suggested_specialty_id is None
    assert "chest_pain_with_breathing_difficulty" in response.sources
    assert "book" not in response.answer.casefold()
    assert classifier.history_lengths == []
    assert retriever.calls == 0
    assert len(store.get_history("session_emergency")) == 2


def test_arabic_emergency_answers_in_arabic() -> None:
    workflow, _ = build_workflow()

    response = workflow.invoke(
        ChatRequest(
            session_id="session_emergency_ar",
            message="عندي ألم في الصدر من الصباح وأحس بضيق في التنفس",
        )
    )

    assert isinstance(response, MedicalResponse)
    assert response.language is Language.ARABIC
    assert response.urgency is Urgency.EMERGENCY
    assert "الطوارئ" in response.answer


def test_urgent_triage_raises_routine_medical_answer() -> None:
    passage = RetrievedPassage(
        id="test_chest_en",
        language=Language.ENGLISH,
        topic="chest pain",
        content="Test-only placeholder context.",
        keywords=["chest", "pain"],
    )
    workflow, _ = build_workflow(passages=[passage])

    response = workflow.invoke(
        ChatRequest(
            session_id="session_urgent",
            message="I get chest pain when I climb stairs",
        )
    )

    assert isinstance(response, MedicalResponse)
    assert response.urgency is Urgency.URGENT
    assert response.answer.startswith("Some of the symptoms")
    assert response.sources == ["test_chest_en", "chest_pain"]


class FixedResponder:
    def __init__(self, specialty_id: str | None) -> None:
        self._specialty_id = specialty_id

    def generate(self, message, history, context) -> MedicalResponse:
        del message, history
        return MedicalResponse(
            language=Language.ENGLISH,
            answer="Rest and drink fluids.",
            urgency=Urgency.ROUTINE,
            suggested_specialty_id=self._specialty_id,
            sources=[passage.id for passage in context],
        )


def build_workflow_with_responder(responder) -> ChatWorkflow:
    passage = RetrievedPassage(
        id="test_headache_en",
        language=Language.ENGLISH,
        topic="headache",
        content="Test-only placeholder context.",
        keywords=["headache"],
    )
    return ChatWorkflow(
        classifier=MockIntentClassifier(),
        medical_retriever=MockMedicalRetriever([passage]),
        medical_responder=responder,
        directory=HospitalDirectory.from_json(DATASET_PATH),
        safety_triage=SafetyTriageService(
            KeywordSafetyRuleEngine.from_json(SAFETY_RULES_PATH)
        ),
    )


def test_medical_answer_ends_with_specialty_booking_suggestion() -> None:
    workflow = build_workflow_with_responder(FixedResponder("specialty_neurology"))

    response = workflow.invoke(
        ChatRequest(session_id="session_suggest", message="I have a headache")
    )

    assert isinstance(response, MedicalResponse)
    assert response.answer == (
        "Rest and drink fluids. Would you like me to book an appointment "
        "with one of our Neurology doctors?"
    )
    assert response.suggested_specialty_id == "specialty_neurology"


def test_unknown_suggested_specialty_falls_back_to_generic_suggestion() -> None:
    workflow = build_workflow_with_responder(FixedResponder("specialty_invented"))

    response = workflow.invoke(
        ChatRequest(session_id="session_invented", message="I have a headache")
    )

    assert isinstance(response, MedicalResponse)
    assert response.answer.endswith("with one of our doctors?")
    assert response.suggested_specialty_id is None


def test_arabic_answer_gets_arabic_booking_suggestion() -> None:
    passage = RetrievedPassage(
        id="test_headache_ar",
        language=Language.ARABIC,
        topic="صداع",
        content="نص تجريبي.",
        keywords=["صداع"],
    )
    workflow, _ = build_workflow(passages=[passage])

    response = workflow.invoke(
        ChatRequest(session_id="session_suggest_ar", message="عندي صداع")
    )

    assert isinstance(response, MedicalResponse)
    assert response.answer.endswith("أحد أطباء الطب العام لدينا؟")


def test_no_context_answer_still_suggests_booking() -> None:
    workflow, _ = build_workflow()

    response = workflow.invoke(
        ChatRequest(session_id="session_no_context_booking", message="I feel odd")
    )

    assert isinstance(response, MedicalResponse)
    assert "book an appointment" in response.answer


def test_booking_missing_branch_offers_only_the_doctors_branches() -> None:
    workflow, _ = build_workflow()

    response = workflow.invoke(
        ChatRequest(
            session_id="session_branch_options",
            message="Book an appointment with Dr. Sarah",
        )
    )

    assert isinstance(response, ActionResponse)
    assert response.missing_fields == ["branch"]
    assert [option.id for option in response.options] == ["branch_cairo"]
    assert response.question == "Which branch would you prefer: Cairo Branch?"


def test_booking_missing_doctor_offers_matching_doctors() -> None:
    workflow, _ = build_workflow()

    response = workflow.invoke(
        ChatRequest(
            session_id="session_doctor_options",
            message="Book a neurology appointment at the Cairo branch",
        )
    )

    assert isinstance(response, ActionResponse)
    assert response.status is ActionStatus.NEEDS_CLARIFICATION
    assert response.missing_fields == ["doctor"]
    assert [option.id for option in response.options] == ["doctor_sarah_hassan"]
    assert "Dr. Sarah Hassan" in response.question


def test_booking_doctor_not_at_branch_lists_available_doctors() -> None:
    workflow, _ = build_workflow()
    directory = HospitalDirectory.from_json(DATASET_PATH)

    response = workflow.invoke(
        ChatRequest(
            session_id="session_wrong_branch",
            message="Book an appointment with Dr. Layla at the Cairo branch",
        )
    )

    assert isinstance(response, ActionResponse)
    assert response.missing_fields == ["doctor"]
    assert response.question.startswith("I could not find that doctor.")
    assert [option.id for option in response.options] == [
        doctor.id for doctor in directory.list_doctors(branch_id="branch_cairo")
    ]


def test_arabic_clarification_lists_arabic_names() -> None:
    workflow, _ = build_workflow()

    response = workflow.invoke(
        ChatRequest(session_id="session_options_ar", message="احجز موعد مع د. سارة")
    )

    assert isinstance(response, ActionResponse)
    assert response.missing_fields == ["branch"]
    assert "فرع القاهرة" in response.question


def chat(workflow: ChatWorkflow, session_id: str, message: str):
    return workflow.invoke(ChatRequest(session_id=session_id, message=message))


def test_yes_after_medical_answer_books_the_suggested_specialty() -> None:
    workflow = build_workflow_with_responder(FixedResponder("specialty_neurology"))
    session = "session_multi_turn"

    assert isinstance(chat(workflow, session, "I have a headache"), MedicalResponse)

    branch_question = chat(workflow, session, "Yes")
    assert isinstance(branch_question, ActionResponse)
    assert branch_question.action.value == "book_appointment"
    assert branch_question.missing_fields == ["branch"]

    doctor_question = chat(workflow, session, "Cairo")
    assert isinstance(doctor_question, ActionResponse)
    assert doctor_question.missing_fields == ["doctor"]
    assert [option.id for option in doctor_question.options] == [
        "doctor_sarah_hassan"
    ]

    booking = chat(workflow, session, "Dr. Sarah")
    assert isinstance(booking, ActionResponse)
    assert booking.status is ActionStatus.READY
    assert booking.data.doctor.id == "doctor_sarah_hassan"
    assert booking.data.branch.id == "branch_cairo"


def test_arabic_yes_after_medical_answer_starts_booking() -> None:
    passage = RetrievedPassage(
        id="test_headache_ar",
        language=Language.ARABIC,
        topic="صداع",
        content="نص تجريبي.",
        keywords=["صداع"],
    )
    workflow, _ = build_workflow(passages=[passage])

    chat(workflow, "session_yes_ar", "عندي صداع")
    response = chat(workflow, "session_yes_ar", "أيوة")

    assert isinstance(response, ActionResponse)
    assert response.action.value == "book_appointment"


def test_doctor_named_earlier_is_kept_while_asking_for_branch() -> None:
    workflow, _ = build_workflow()

    chat(workflow, "session_keep_doctor", "Book an appointment with Dr. Sarah")
    booking = chat(workflow, "session_keep_doctor", "The Cairo branch please")

    assert isinstance(booking, ActionResponse)
    assert booking.status is ActionStatus.READY
    assert booking.data.doctor.id == "doctor_sarah_hassan"


def test_booking_after_listing_doctors_reuses_that_branch() -> None:
    workflow, _ = build_workflow()

    chat(
        workflow,
        "session_list_then_book",
        "Who are the cardiologists at the Riyadh branch?",
    )
    booking = chat(workflow, "session_list_then_book", "Book with Dr. Layla")

    assert isinstance(booking, ActionResponse)
    assert booking.status is ActionStatus.READY
    assert booking.data.branch.id == "branch_riyadh"
    assert booking.data.doctor.id == "doctor_layla_nasser"


def test_emergency_clears_the_booking_offer() -> None:
    workflow = build_workflow_with_responder(FixedResponder("specialty_neurology"))
    session = "session_emergency_reset"

    chat(workflow, session, "I have a headache")
    chat(workflow, session, "Now I have chest pain and can't breathe")
    response = chat(workflow, session, "Yes")

    assert isinstance(response, MedicalResponse)


def test_completed_booking_does_not_leak_into_the_next_one() -> None:
    workflow, _ = build_workflow()
    session = "session_after_booking"

    first = chat(workflow, session, "Book with Dr. Sarah at the Cairo branch")
    assert first.status is ActionStatus.READY

    second = chat(workflow, session, "Book an appointment")
    assert isinstance(second, ActionResponse)
    assert second.missing_fields == ["branch"]


@pytest.mark.parametrize(
    ("message", "language", "expected"),
    [
        ("Hello", Language.ENGLISH, "Al Raya Medical Group assistant"),
        ("Thanks!", Language.ENGLISH, "Al Raya Medical Group assistant"),
        ("السلام عليكم", Language.ARABIC, "مجموعة الراية الطبية"),
    ],
)
def test_small_talk_gets_a_plain_message(
    message: str,
    language: Language,
    expected: str,
) -> None:
    workflow, store = build_workflow()

    response = chat(workflow, "session_small_talk", message)

    assert isinstance(response, MessageResponse)
    assert response.language is language
    assert expected in response.answer
    assert store.get_history("session_small_talk")[1].content == response.answer


def test_greeting_with_symptoms_is_still_medical() -> None:
    workflow, _ = build_workflow()

    response = chat(workflow, "session_hi_symptoms", "Hi, I have had a headache all day")

    assert isinstance(response, MedicalResponse)


def test_thanks_after_booking_offer_does_not_start_booking() -> None:
    workflow = build_workflow_with_responder(FixedResponder("specialty_neurology"))

    chat(workflow, "session_thanks", "I have a headache")
    response = chat(workflow, "session_thanks", "Thanks")

    assert isinstance(response, MessageResponse)


def test_follow_up_question_retrieves_context_from_earlier_turn() -> None:
    passage = RetrievedPassage(
        id="test_headache_en",
        language=Language.ENGLISH,
        topic="headache",
        content="Test-only placeholder context.",
        keywords=["headache"],
    )
    workflow, _ = build_workflow(passages=[passage])

    chat(workflow, "session_follow_up", "I have a headache")
    response = chat(workflow, "session_follow_up", "What should I do at night?")

    assert isinstance(response, MedicalResponse)
    assert response.sources == ["test_headache_en"]


class RecordingRewriter:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def rewrite(self, message, history) -> str:
        self.calls.append((message, len(history)))
        return "headache"


def test_injected_query_rewriter_drives_retrieval() -> None:
    passage = RetrievedPassage(
        id="test_headache_en",
        language=Language.ENGLISH,
        topic="headache",
        content="Test-only placeholder context.",
        keywords=["headache"],
    )
    rewriter = RecordingRewriter()
    workflow = ChatWorkflow(
        classifier=MockIntentClassifier(),
        medical_retriever=MockMedicalRetriever([passage]),
        medical_responder=MockMedicalResponder(),
        directory=HospitalDirectory.from_json(DATASET_PATH),
        safety_triage=SafetyTriageService(
            KeywordSafetyRuleEngine.from_json(SAFETY_RULES_PATH)
        ),
        query_rewriter=rewriter,
    )

    response = chat(workflow, "session_rewriter", "It hurts behind my eyes")

    assert rewriter.calls == [("It hurts behind my eyes", 0)]
    assert response.sources == ["test_headache_en"]


class FailingClassifier:
    def classify(self, message, history):
        raise RuntimeError("model server unreachable")


class FailingResponder:
    def generate(self, message, history, context):
        raise RuntimeError("model server unreachable")


def test_classifier_outage_returns_a_polite_message_with_emergency_numbers() -> None:
    store = InMemorySessionStore()
    workflow = ChatWorkflow(
        classifier=FailingClassifier(),
        medical_retriever=MockMedicalRetriever([]),
        medical_responder=MockMedicalResponder(),
        directory=HospitalDirectory.from_json(DATASET_PATH),
        safety_triage=SafetyTriageService(
            KeywordSafetyRuleEngine.from_json(SAFETY_RULES_PATH)
        ),
        session_store=store,
    )

    response = chat(workflow, "session_outage", "عايز أحجز موعد")

    assert isinstance(response, MessageResponse)
    assert response.language is Language.ARABIC
    assert "123" in response.answer and "997" in response.answer


def test_classifier_outage_keeps_a_half_finished_booking() -> None:
    store = InMemorySessionStore()
    draft = ConversationState(
        booking=BookingDraft(doctor_id="doctor_sarah_hassan"),
        pending_action=ActionName.BOOK_APPOINTMENT,
    )
    store.save_state("session_keep", draft)
    workflow = ChatWorkflow(
        classifier=FailingClassifier(),
        medical_retriever=MockMedicalRetriever([]),
        medical_responder=MockMedicalResponder(),
        directory=HospitalDirectory.from_json(DATASET_PATH),
        safety_triage=SafetyTriageService(
            KeywordSafetyRuleEngine.from_json(SAFETY_RULES_PATH)
        ),
        session_store=store,
    )

    chat(workflow, "session_keep", "Cairo")

    assert store.get_state("session_keep") == draft


def test_emergency_is_caught_even_when_the_classifier_is_down() -> None:
    workflow = ChatWorkflow(
        classifier=FailingClassifier(),
        medical_retriever=MockMedicalRetriever([]),
        medical_responder=MockMedicalResponder(),
        directory=HospitalDirectory.from_json(DATASET_PATH),
        safety_triage=SafetyTriageService(
            KeywordSafetyRuleEngine.from_json(SAFETY_RULES_PATH)
        ),
    )

    response = chat(
        workflow, "session_outage_emergency", "I have chest pain and difficulty breathing"
    )

    assert isinstance(response, MedicalResponse)
    assert response.urgency is Urgency.EMERGENCY


def test_responder_outage_falls_back_to_the_approved_passage() -> None:
    workflow = build_workflow_with_responder(FailingResponder())

    response = chat(workflow, "session_responder_down", "I have a headache")

    assert isinstance(response, MedicalResponse)
    assert "Test-only placeholder context." in response.answer
    assert response.sources == ["test_headache_en"]
    assert "book" in response.answer.lower()


class SmallTalkClassifier:
    """Labels every message small talk, as the live model did for "أيوه"."""

    def classify(self, message, history):
        return IntentResult(intent=Intent.SMALL_TALK, language=Language.ARABIC)


def test_yes_after_a_booking_offer_books_even_if_the_model_calls_it_small_talk() -> None:
    store = InMemorySessionStore()
    store.save_state(
        "session_aywa",
        ConversationState(
            booking=BookingDraft(specialty_id="specialty_pediatrics"),
            booking_offered=True,
        ),
    )
    workflow = ChatWorkflow(
        classifier=SmallTalkClassifier(),
        medical_retriever=MockMedicalRetriever([]),
        medical_responder=MockMedicalResponder(),
        directory=HospitalDirectory.from_json(DATASET_PATH),
        safety_triage=SafetyTriageService(
            KeywordSafetyRuleEngine.from_json(SAFETY_RULES_PATH)
        ),
        session_store=store,
    )

    response = chat(workflow, "session_aywa", "أيوه")

    assert isinstance(response, ActionResponse)
    assert response.action.value == "book_appointment"
    assert response.missing_fields == ["branch"]


class FindDoctorClassifier:
    """Reads a bare doctor name as find_doctor, as the live model did."""

    def classify(self, message, history):
        return IntentResult(
            intent=Intent.FIND_DOCTOR,
            language=Language.ENGLISH,
            doctor_name=message,
        )


def test_doctor_name_answering_which_doctor_completes_the_booking() -> None:
    store = InMemorySessionStore()
    store.save_state(
        "session_pick_doctor",
        ConversationState(
            booking=BookingDraft(
                branch_id="branch_cairo", specialty_id="specialty_neurology"
            ),
            pending_action=ActionName.BOOK_APPOINTMENT,
        ),
    )
    workflow = ChatWorkflow(
        classifier=FindDoctorClassifier(),
        medical_retriever=MockMedicalRetriever([]),
        medical_responder=MockMedicalResponder(),
        directory=HospitalDirectory.from_json(DATASET_PATH),
        safety_triage=SafetyTriageService(
            KeywordSafetyRuleEngine.from_json(SAFETY_RULES_PATH)
        ),
        session_store=store,
    )

    response = chat(workflow, "session_pick_doctor", "Dr. Sarah Hassan")

    assert isinstance(response, ActionResponse)
    assert response.action.value == "book_appointment"
    assert response.status is ActionStatus.READY
    assert response.data.doctor.id == "doctor_sarah_hassan"


def test_a_full_doctor_question_during_a_booking_stays_a_question() -> None:
    store = InMemorySessionStore()
    store.save_state(
        "session_ask_doctor",
        ConversationState(pending_action=ActionName.BOOK_APPOINTMENT),
    )
    workflow = ChatWorkflow(
        classifier=FindDoctorClassifier(),
        medical_retriever=MockMedicalRetriever([]),
        medical_responder=MockMedicalResponder(),
        directory=HospitalDirectory.from_json(DATASET_PATH),
        safety_triage=SafetyTriageService(
            KeywordSafetyRuleEngine.from_json(SAFETY_RULES_PATH)
        ),
        session_store=store,
    )

    response = chat(
        workflow, "session_ask_doctor", "Which branches does Dr. Sarah Hassan work at?"
    )

    assert isinstance(response, ActionResponse)
    assert response.action.value == "find_doctor"


class ScriptedClassifier:
    """Returns a prepared intent per message, like a model would."""

    def __init__(self, replies: dict[str, IntentResult]) -> None:
        self._replies = replies

    def classify(self, message, history):
        return self._replies.get(
            message, IntentResult(intent=Intent.UNKNOWN, language=Language.ENGLISH)
        )


def scripted_workflow(replies: dict[str, IntentResult], state: ConversationState):
    store = InMemorySessionStore()
    store.save_state("session_script", state)
    workflow = ChatWorkflow(
        classifier=ScriptedClassifier(replies),
        medical_retriever=MockMedicalRetriever([]),
        medical_responder=MockMedicalResponder(),
        directory=HospitalDirectory.from_json(DATASET_PATH),
        safety_triage=SafetyTriageService(
            KeywordSafetyRuleEngine.from_json(SAFETY_RULES_PATH)
        ),
        session_store=store,
    )
    return workflow, store


BOOK = IntentResult(intent=Intent.BOOK_APPOINTMENT, language=Language.ENGLISH)


def test_single_doctor_question_names_the_branch_and_yes_books_them() -> None:
    workflow, _ = scripted_workflow(
        {"yes please": BOOK, "yes": BOOK},
        ConversationState(
            booking=BookingDraft(
                branch_id="branch_cairo", specialty_id="specialty_orthopedics"
            ),
            booking_offered=True,
        ),
    )

    question = chat(workflow, "session_script", "yes please")
    assert question.missing_fields == ["doctor"]
    assert "Cairo Branch" in question.question
    assert "Dr. Hany Salem" in question.question
    assert "Shall I book" in question.question

    booking = chat(workflow, "session_script", "yes")
    assert booking.status is ActionStatus.READY
    assert booking.data.doctor.id == "doctor_hany_salem"
    assert booking.data.branch.id == "branch_cairo"


def test_several_doctors_question_names_branch_and_specialty() -> None:
    workflow, _ = scripted_workflow(
        {"yes": BOOK},
        ConversationState(
            booking=BookingDraft(
                branch_id="branch_alexandria",
                specialty_id="specialty_general_medicine",
            ),
            booking_offered=True,
        ),
    )

    question = chat(workflow, "session_script", "yes")

    assert question.question.startswith(
        "Which General Medicine doctor at Alexandria Branch would you prefer"
    )
    assert len(question.options) == 2


@pytest.mark.parametrize("reply", ["no", "I told you no", "no thanks"])
def test_no_to_a_doctor_question_cancels_the_booking(reply) -> None:
    workflow, store = scripted_workflow(
        {reply: BOOK},  # the model may still call it a booking
        ConversationState(
            booking=BookingDraft(
                branch_id="branch_cairo",
                specialty_id="specialty_orthopedics",
                doctor_id="doctor_hany_salem",
            ),
            pending_action=ActionName.BOOK_APPOINTMENT,
        ),
    )

    response = chat(workflow, "session_script", reply)

    assert isinstance(response, MessageResponse)
    assert "haven't booked anything" in response.answer
    assert "Alexandria Branch" in response.answer  # also offers orthopedics
    after = store.get_state("session_script")
    assert after.pending_action is None
    assert after.booking.doctor_id is None
    assert after.booking.branch_id == "branch_cairo"


def test_arabic_no_to_a_booking_offer_is_acknowledged() -> None:
    workflow, _ = scripted_workflow(
        {},
        ConversationState(
            booking=BookingDraft(specialty_id="specialty_pediatrics"),
            booking_offered=True,
        ),
    )

    response = chat(workflow, "session_script", "لا شكرا")

    assert isinstance(response, MessageResponse)
    assert "لم أحجز" in response.answer


def test_no_with_a_branch_continues_the_booking_there() -> None:
    workflow, _ = scripted_workflow(
        {
            "No, Alexandria": IntentResult(
                intent=Intent.BOOK_APPOINTMENT,
                language=Language.ENGLISH,
                branch_name="Alexandria",
            )
        },
        ConversationState(
            booking=BookingDraft(
                branch_id="branch_cairo",
                specialty_id="specialty_orthopedics",
                doctor_id="doctor_hany_salem",
            ),
            pending_action=ActionName.BOOK_APPOINTMENT,
        ),
    )

    response = chat(workflow, "session_script", "No, Alexandria")

    assert isinstance(response, ActionResponse)
    assert response.status is ActionStatus.READY
    assert response.data.branch.id == "branch_alexandria"


@pytest.mark.parametrize(
    "message, declining",
    [
        ("no", True),
        ("Nope", True),
        ("لا", True),
        ("مش عايز", True),
        ("مش فاهم", False),
        ("yes", False),
        ("no, I have no fever but my head really hurts a lot", False),
    ],
)
def test_is_declining(message, declining) -> None:
    from medical_chatbot.workflow.graph import is_declining

    assert is_declining(message) is declining


class NoGuidanceResponder:
    def generate(self, message, history, context):
        from medical_chatbot.llm import NoMatchingGuidance

        raise NoMatchingGuidance(message)


def test_unmatched_passages_give_the_no_guidance_answer_not_their_text() -> None:
    workflow = build_workflow_with_responder(NoGuidanceResponder())

    response = chat(workflow, "session_no_guidance", "I burned my hand on the stove")

    assert isinstance(response, MedicalResponse)
    assert "do not have enough approved medical information" in response.answer
    assert "Test-only placeholder context." not in response.answer
    assert response.sources == []

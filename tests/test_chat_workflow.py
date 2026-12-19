from pathlib import Path

from medical_chatbot.chat import (
    ActionResponse,
    ActionStatus,
    ChatRequest,
    InMemorySessionStore,
    Intent,
    IntentResult,
    Language,
    MedicalResponse,
)
from medical_chatbot.knowledge import MockMedicalRetriever, RetrievedPassage
from medical_chatbot.llm import MockIntentClassifier, MockMedicalResponder
from medical_chatbot.services import HospitalDirectory
from medical_chatbot.workflow import ChatWorkflow


DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "hospital"
    / "hospital_dataset.json"
)


def build_workflow(*, passages: list[RetrievedPassage] | None = None):
    store = InMemorySessionStore()
    workflow = ChatWorkflow(
        classifier=MockIntentClassifier(),
        medical_retriever=MockMedicalRetriever(passages or []),
        medical_responder=MockMedicalResponder(),
        directory=HospitalDirectory.from_json(DATASET_PATH),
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
        session_store=store,
    )

    workflow.invoke(ChatRequest(session_id="session_123", message="First"))
    workflow.invoke(ChatRequest(session_id="session_123", message="Second"))

    assert classifier.history_lengths == [0, 2]


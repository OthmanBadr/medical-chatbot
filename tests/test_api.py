from pathlib import Path

from fastapi.testclient import TestClient

from medical_chatbot.api import app, create_app
from medical_chatbot.chat import InMemorySessionStore, Language
from medical_chatbot.knowledge import MockMedicalRetriever, RetrievedPassage
from medical_chatbot.llm import MockIntentClassifier, MockMedicalResponder
from medical_chatbot.services import HospitalDirectory
from medical_chatbot.safety import KeywordSafetyRuleEngine, SafetyTriageService
from medical_chatbot.workflow import ChatWorkflow


client = TestClient(app)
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


def chat_client(*, passages: list[RetrievedPassage] | None = None) -> TestClient:
    directory = HospitalDirectory.from_json(DATASET_PATH)
    workflow = ChatWorkflow(
        classifier=MockIntentClassifier(),
        medical_retriever=MockMedicalRetriever(passages or []),
        medical_responder=MockMedicalResponder(),
        directory=directory,
        safety_triage=SafetyTriageService(
            KeywordSafetyRuleEngine.from_json(SAFETY_RULES_PATH)
        ),
        session_store=InMemorySessionStore(),
    )
    return TestClient(create_app(directory=directory, workflow=workflow))


def test_health_check() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_list_branches_action_response() -> None:
    response = client.get("/api/v1/branches")

    assert response.status_code == 200
    body = response.json()
    assert body["action"] == "list_branches"
    assert [branch["id"] for branch in body["branches"]] == [
        "branch_alexandria",
        "branch_cairo",
        "branch_riyadh",
    ]


def test_list_branch_specialties() -> None:
    response = client.get("/api/v1/branches/branch_alexandria/specialties")

    assert response.status_code == 200
    body = response.json()
    assert body["action"] == "list_specialties"
    assert body["branch_id"] == "branch_alexandria"
    assert all(
        specialty["id"] != "specialty_gastroenterology"
        for specialty in body["specialties"]
    )


def test_filter_doctors_for_riyadh_cardiology() -> None:
    response = client.get(
        "/api/v1/doctors",
        params={
            "branch_id": "branch_riyadh",
            "specialty_id": "specialty_cardiology",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["action"] == "list_doctors"
    assert [doctor["id"] for doctor in body["doctors"]] == [
        "doctor_layla_nasser"
    ]


def test_find_doctor_by_arabic_name() -> None:
    response = client.get("/api/v1/doctors", params={"name": "سارة"})

    assert response.status_code == 200
    assert response.json()["doctors"][0]["id"] == "doctor_sarah_hassan"


def test_resolve_booking_action() -> None:
    response = client.post(
        "/api/v1/bookings/resolve",
        json={
            "doctor_id": "doctor_sarah_hassan",
            "branch_id": "branch_cairo",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["action"] == "book_appointment"
    assert body["status"] == "ready"
    assert body["hospital"]["id"] == "hospital_al_raya"
    assert body["specialty"]["id"] == "specialty_neurology"


def test_booking_rejects_invalid_doctor_branch_combination() -> None:
    response = client.post(
        "/api/v1/bookings/resolve",
        json={
            "doctor_id": "doctor_sarah_hassan",
            "branch_id": "branch_alexandria",
        },
    )

    assert response.status_code == 409
    assert "does not work" in response.json()["detail"]


def test_unknown_branch_returns_not_found() -> None:
    response = client.get("/api/v1/branches/branch_unknown/specialties")

    assert response.status_code == 404
    assert "unknown branch" in response.json()["detail"]


def test_chat_endpoint_returns_structured_action_response() -> None:
    response = chat_client().post(
        "/api/v1/chat",
        json={
            "session_id": "session_chat_action",
            "message": "Who are the cardiologists at the Riyadh branch?",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "action"
    assert body["action"] == "list_doctors"
    assert body["data"]["doctors"][0]["id"] == "doctor_layla_nasser"


def test_chat_endpoint_returns_grounded_medical_response() -> None:
    passage = RetrievedPassage(
        id="test_headache_en",
        language=Language.ENGLISH,
        topic="headache",
        content="Test-only placeholder context.",
        keywords=["headache"],
    )
    response = chat_client(passages=[passage]).post(
        "/api/v1/chat",
        json={
            "session_id": "session_chat_medical",
            "message": "I have a headache",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "medical"
    assert body["sources"] == ["test_headache_en"]


def test_chat_endpoint_rejects_blank_message() -> None:
    response = chat_client().post(
        "/api/v1/chat",
        json={"session_id": "session_blank", "message": "   "},
    )

    assert response.status_code == 422


def test_default_app_reports_unconfigured_chat_workflow() -> None:
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "session_default", "message": "Hello"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "chat workflow is not configured"


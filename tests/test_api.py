from fastapi.testclient import TestClient

from medical_chatbot.api import app


client = TestClient(app)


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


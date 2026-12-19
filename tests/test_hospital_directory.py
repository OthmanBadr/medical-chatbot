from pathlib import Path

import pytest

from medical_chatbot.services import (
    EntityNotFoundError,
    HospitalDirectory,
    InvalidBookingError,
)


DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "hospital"
    / "hospital_dataset.json"
)


@pytest.fixture
def directory() -> HospitalDirectory:
    return HospitalDirectory.from_json(DATASET_PATH)


def test_list_branches_is_deterministically_ordered(
    directory: HospitalDirectory,
) -> None:
    assert [branch.id for branch in directory.list_branches()] == [
        "branch_alexandria",
        "branch_cairo",
        "branch_riyadh",
    ]


def test_list_specialties_for_alexandria(directory: HospitalDirectory) -> None:
    specialty_ids = {
        specialty.id
        for specialty in directory.list_specialties("branch_alexandria")
    }

    assert "specialty_neurology" in specialty_ids
    assert "specialty_gastroenterology" not in specialty_ids


def test_list_cardiologists_at_riyadh(directory: HospitalDirectory) -> None:
    doctors = directory.list_doctors(
        branch_id="branch_riyadh",
        specialty_id="specialty_cardiology",
    )

    assert [doctor.id for doctor in doctors] == ["doctor_layla_nasser"]


@pytest.mark.parametrize(
    ("query", "expected_id"),
    [
        ("Sarah", "doctor_sarah_hassan"),
        ("سارة", "doctor_sarah_hassan"),
    ],
)
def test_find_doctor_by_bilingual_name_fragment(
    directory: HospitalDirectory,
    query: str,
    expected_id: str,
) -> None:
    matches = directory.find_doctors(query)

    assert [doctor.id for doctor in matches] == [expected_id]


def test_get_booking_details_returns_verified_entities(
    directory: HospitalDirectory,
) -> None:
    details = directory.get_booking_details(
        doctor_id="doctor_sarah_hassan",
        branch_id="branch_cairo",
    )

    assert details.hospital.id == "hospital_al_raya"
    assert details.branch.id == "branch_cairo"
    assert details.specialty.id == "specialty_neurology"
    assert details.doctor.id == "doctor_sarah_hassan"


def test_booking_rejects_branch_where_doctor_does_not_work(
    directory: HospitalDirectory,
) -> None:
    with pytest.raises(InvalidBookingError, match="does not work"):
        directory.get_booking_details(
            doctor_id="doctor_sarah_hassan",
            branch_id="branch_alexandria",
        )


def test_unknown_filters_raise_clear_error(directory: HospitalDirectory) -> None:
    with pytest.raises(EntityNotFoundError, match="unknown branch"):
        directory.list_doctors(branch_id="branch_unknown")



@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("سرة", ["doctor_sarah_hassan"]),  # speech-to-text dropped a letter
        ("دكتوره ساره", ["doctor_sarah_hassan"]),  # ه for ة
        ("Dr. Sara Hasan", ["doctor_sarah_hassan"]),
    ],
)
def test_doctor_names_a_letter_off_still_match(query, expected) -> None:
    directory = HospitalDirectory.from_json(DATASET_PATH)

    assert [doctor.id for doctor in directory.find_doctors(query)] == expected


def test_unrelated_names_do_not_match_loosely() -> None:
    directory = HospitalDirectory.from_json(DATASET_PATH)

    assert directory.find_doctors("Dr. Mohsen") == []
    assert directory.find_doctors("Zu") == []

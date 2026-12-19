import json
from pathlib import Path

import pytest

from medical_chatbot.domain import HospitalDataset
from medical_chatbot.services import (
    HospitalDirectory,
    HospitalEntityResolver,
    ResolutionStatus,
)


DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "hospital"
    / "hospital_dataset.json"
)


def resolver() -> HospitalEntityResolver:
    return HospitalEntityResolver(HospitalDirectory.from_json(DATASET_PATH))


def test_resolve_branch_by_english_and_arabic_name() -> None:
    entity_resolver = resolver()

    assert entity_resolver.resolve_branch("Riyadh").value.id == "branch_riyadh"
    assert entity_resolver.resolve_branch("الرياض").value.id == "branch_riyadh"


def test_resolve_specialty_alias() -> None:
    resolution = resolver().resolve_specialty("cardiologist")

    assert resolution.status is ResolutionStatus.RESOLVED
    assert resolution.value.id == "specialty_cardiology"


def test_resolve_doctor_ignores_title_and_punctuation() -> None:
    resolution = resolver().resolve_doctor("Dr. Sarah")

    assert resolution.status is ResolutionStatus.RESOLVED
    assert resolution.value.id == "doctor_sarah_hassan"


def test_missing_and_unknown_names_have_distinct_statuses() -> None:
    entity_resolver = resolver()

    assert (
        entity_resolver.resolve_branch(None).status
        is ResolutionStatus.MISSING
    )
    assert (
        entity_resolver.resolve_branch("London").status
        is ResolutionStatus.NOT_FOUND
    )


def test_ambiguous_doctor_name_returns_all_candidates() -> None:
    raw_data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    raw_data["doctors"].append(
        {
            "id": "doctor_ahmed_nasser",
            "name": {"en": "Dr. Ahmed Nasser", "ar": "د. أحمد ناصر"},
            "specialty_id": "specialty_cardiology",
            "branch_ids": ["branch_cairo"],
            "languages": ["ar", "en"],
        }
    )
    dataset = HospitalDataset.model_validate(raw_data)
    entity_resolver = HospitalEntityResolver(HospitalDirectory(dataset))

    resolution = entity_resolver.resolve_doctor("Ahmed")

    assert resolution.status is ResolutionStatus.AMBIGUOUS
    assert {doctor.id for doctor in resolution.matches} == {
        "doctor_ahmed_mansour",
        "doctor_ahmed_nasser",
    }



@pytest.mark.parametrize(
    "name, specialty_id",
    [
        ("cardiologists", "specialty_cardiology"),
        ("heart doctors", "specialty_cardiology"),
        ("دكتور قلب", "specialty_cardiology"),
        ("أطباء القلب", "specialty_cardiology"),
        ("neurologists", "specialty_neurology"),
        ("pediatricians", "specialty_pediatrics"),
        ("دكاترة الأطفال", "specialty_pediatrics"),
        ("دكتور عظام", "specialty_orthopedics"),
        ("skin doctor", "specialty_dermatology"),
        ("ENT", "specialty_ent"),
        ("الأنف والأذن والحنجرة", "specialty_ent"),
        ("Gastroenterology", "specialty_gastroenterology"),
        ("الطب العام", "specialty_general_medicine"),
    ],
)
def test_specialty_resolves_from_everyday_and_plural_names(name, specialty_id) -> None:
    resolver = HospitalEntityResolver(HospitalDirectory.from_json(DATASET_PATH))

    result = resolver.resolve_specialty(name)

    assert result.status is ResolutionStatus.RESOLVED
    assert [specialty.id for specialty in result.matches] == [specialty_id]


def test_generic_doctor_word_alone_is_not_a_specialty() -> None:
    resolver = HospitalEntityResolver(HospitalDirectory.from_json(DATASET_PATH))

    assert resolver.resolve_specialty("doctors").status is ResolutionStatus.NOT_FOUND


def test_two_specialties_in_one_name_are_ambiguous() -> None:
    resolver = HospitalEntityResolver(HospitalDirectory.from_json(DATASET_PATH))

    result = resolver.resolve_specialty("ear and heart")

    assert result.status is ResolutionStatus.AMBIGUOUS
    assert {specialty.id for specialty in result.matches} == {
        "specialty_cardiology",
        "specialty_ent",
    }

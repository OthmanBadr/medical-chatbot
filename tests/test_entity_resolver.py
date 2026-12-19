import json
from pathlib import Path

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


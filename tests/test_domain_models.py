import pytest
from pydantic import ValidationError

from medical_chatbot.domain import Doctor, LocalizedText


def test_doctor_accepts_valid_bilingual_data() -> None:
    doctor = Doctor(
        id="doctor_sarah_hassan",
        name=LocalizedText(en="Dr. Sarah Hassan", ar="د. سارة حسن"),
        specialty_id="specialty_neurology",
        branch_ids=["branch_cairo"],
        languages=["ar", "en"],
    )

    assert doctor.name.ar == "د. سارة حسن"
    assert doctor.branch_ids == ["branch_cairo"]


def test_entity_id_rejects_display_text() -> None:
    with pytest.raises(ValidationError):
        Doctor(
            id="Doctor Sarah Hassan",
            name=LocalizedText(en="Dr. Sarah Hassan", ar="د. سارة حسن"),
            specialty_id="specialty_neurology",
            branch_ids=["branch_cairo"],
            languages=["ar", "en"],
        )


def test_doctor_rejects_duplicate_branch_relationships() -> None:
    with pytest.raises(ValidationError, match="values must be unique"):
        Doctor(
            id="doctor_sarah_hassan",
            name=LocalizedText(en="Dr. Sarah Hassan", ar="د. سارة حسن"),
            specialty_id="specialty_neurology",
            branch_ids=["branch_cairo", "branch_cairo"],
            languages=["ar", "en"],
        )


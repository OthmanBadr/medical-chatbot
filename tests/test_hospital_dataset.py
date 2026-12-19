import copy
import json

import pytest
from pydantic import ValidationError

from medical_chatbot.data import load_hospital_dataset
from medical_chatbot.domain import HospitalDataset


def valid_dataset() -> dict:
    return {
        "hospitals": [
            {
                "id": "hospital_al_raya",
                "name": {
                    "en": "Al Raya Medical Group",
                    "ar": "مجموعة الراية الطبية",
                },
            }
        ],
        "specialties": [
            {
                "id": "specialty_neurology",
                "name": {"en": "Neurology", "ar": "طب الأعصاب"},
            }
        ],
        "branches": [
            {
                "id": "branch_cairo",
                "hospital_id": "hospital_al_raya",
                "name": {"en": "Cairo Branch", "ar": "فرع القاهرة"},
                "city": {"en": "Cairo", "ar": "القاهرة"},
                "country": {"en": "Egypt", "ar": "مصر"},
                "specialty_ids": ["specialty_neurology"],
            }
        ],
        "doctors": [
            {
                "id": "doctor_sarah_hassan",
                "name": {"en": "Dr. Sarah Hassan", "ar": "د. سارة حسن"},
                "specialty_id": "specialty_neurology",
                "branch_ids": ["branch_cairo"],
                "languages": ["ar", "en"],
            }
        ],
    }


def test_loader_reads_and_validates_utf8_json(tmp_path) -> None:
    dataset_path = tmp_path / "hospital_dataset.json"
    dataset_path.write_text(
        json.dumps(valid_dataset(), ensure_ascii=False),
        encoding="utf-8",
    )

    dataset = load_hospital_dataset(dataset_path)

    assert dataset.doctors[0].name.ar == "د. سارة حسن"


def test_dataset_rejects_duplicate_entity_ids() -> None:
    raw_data = valid_dataset()
    raw_data["doctors"].append(copy.deepcopy(raw_data["doctors"][0]))

    with pytest.raises(ValidationError, match="duplicate doctor id"):
        HospitalDataset.model_validate(raw_data)


def test_dataset_rejects_unknown_branch_reference() -> None:
    raw_data = valid_dataset()
    raw_data["doctors"][0]["branch_ids"] = ["branch_alexandria"]

    with pytest.raises(ValidationError, match="unknown branch"):
        HospitalDataset.model_validate(raw_data)


def test_dataset_rejects_doctor_specialty_unavailable_at_branch() -> None:
    raw_data = valid_dataset()
    raw_data["specialties"].append(
        {
            "id": "specialty_cardiology",
            "name": {"en": "Cardiology", "ar": "طب القلب"},
        }
    )
    raw_data["doctors"][0]["specialty_id"] = "specialty_cardiology"

    with pytest.raises(ValidationError, match="not offered by branch"):
        HospitalDataset.model_validate(raw_data)


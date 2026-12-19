from pathlib import Path

import pytest
from pydantic import ValidationError

from medical_chatbot.chat import Language
from medical_chatbot.knowledge import MedicalKnowledgeBase, load_medical_knowledge
from medical_chatbot.services import HospitalDirectory


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
KNOWLEDGE_PATH = DATA_DIR / "knowledge_base" / "medical_knowledge.json"
HOSPITAL_PATH = DATA_DIR / "hospital" / "hospital_dataset.json"


@pytest.fixture(scope="module")
def knowledge() -> MedicalKnowledgeBase:
    return load_medical_knowledge(KNOWLEDGE_PATH)


def test_knowledge_file_loads_and_validates(knowledge: MedicalKnowledgeBase) -> None:
    assert len(knowledge.entries) >= 20


def test_every_recommended_specialty_exists_at_the_hospital(
    knowledge: MedicalKnowledgeBase,
) -> None:
    hospital_specialties = {
        specialty.id
        for specialty in HospitalDirectory.from_json(HOSPITAL_PATH).list_specialties()
    }

    for entry in knowledge.entries:
        assert entry.recommended_specialty_id in hospital_specialties, entry.id


def test_each_entry_yields_one_passage_per_language(
    knowledge: MedicalKnowledgeBase,
) -> None:
    passages = knowledge.passages()

    assert len(passages) == 2 * len(knowledge.entries)
    headache = {passage.id: passage for passage in passages}
    assert headache["tension_headache_en"].language is Language.ENGLISH
    assert headache["tension_headache_ar"].language is Language.ARABIC
    assert headache["tension_headache_ar"].topic == "الصداع"
    assert (
        headache["tension_headache_ar"].recommended_specialty_id
        == "specialty_general_medicine"
    )


def test_duplicate_entry_ids_are_rejected(knowledge: MedicalKnowledgeBase) -> None:
    entry = knowledge.entries[0].model_dump()

    with pytest.raises(ValidationError):
        MedicalKnowledgeBase.model_validate({"entries": [entry, entry]})


def test_entries_require_arabic_keywords(knowledge: MedicalKnowledgeBase) -> None:
    entry = knowledge.entries[0].model_dump()
    entry["keywords"]["ar"] = []

    with pytest.raises(ValidationError):
        MedicalKnowledgeBase.model_validate({"entries": [entry]})


def test_invalid_json_reports_the_file(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")

    with pytest.raises(ValueError, match="broken.json"):
        load_medical_knowledge(broken)

from pathlib import Path

from medical_chatbot.data import load_hospital_dataset


DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "hospital"
    / "hospital_dataset.json"
)


def test_committed_hospital_dataset_is_valid() -> None:
    dataset = load_hospital_dataset(DATASET_PATH)

    assert len(dataset.hospitals) == 1
    assert len(dataset.branches) == 3
    assert len(dataset.specialties) == 8
    assert len(dataset.doctors) == 19


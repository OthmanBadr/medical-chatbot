"""Load and validate hospital directory data from JSON."""

import json
from pathlib import Path

from medical_chatbot.domain import HospitalDataset


def load_hospital_dataset(path: str | Path) -> HospitalDataset:
    """Read a UTF-8 JSON file and validate the complete hospital dataset."""
    dataset_path = Path(path)

    try:
        raw_data = json.loads(dataset_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in hospital dataset '{dataset_path}': {exc.msg}"
        ) from exc

    return HospitalDataset.model_validate(raw_data)


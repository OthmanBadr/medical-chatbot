"""Aggregate validation for a complete hospital directory dataset."""

from typing import Protocol, Self, TypeVar

from pydantic import Field, model_validator

from medical_chatbot.domain.models import Branch, Doctor, DomainModel, Hospital, Specialty


class _IdentifiedEntity(Protocol):
    id: str


EntityT = TypeVar("EntityT", bound=_IdentifiedEntity)


class HospitalDataset(DomainModel):
    """A connected hospital directory with validated entity relationships."""

    hospitals: list[Hospital] = Field(min_length=1)
    specialties: list[Specialty] = Field(min_length=1)
    branches: list[Branch] = Field(min_length=1)
    doctors: list[Doctor] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_relationships(self) -> Self:
        hospital_ids = self._unique_ids(self.hospitals, "hospital")
        specialty_ids = self._unique_ids(self.specialties, "specialty")
        branches_by_id = self._unique_entities(self.branches, "branch")
        self._unique_ids(self.doctors, "doctor")

        for branch in self.branches:
            if branch.hospital_id not in hospital_ids:
                raise ValueError(
                    f"branch '{branch.id}' references unknown hospital "
                    f"'{branch.hospital_id}'"
                )

            for specialty_id in branch.specialty_ids:
                if specialty_id not in specialty_ids:
                    raise ValueError(
                        f"branch '{branch.id}' references unknown specialty "
                        f"'{specialty_id}'"
                    )

        for doctor in self.doctors:
            if doctor.specialty_id not in specialty_ids:
                raise ValueError(
                    f"doctor '{doctor.id}' references unknown specialty "
                    f"'{doctor.specialty_id}'"
                )

            for branch_id in doctor.branch_ids:
                branch = branches_by_id.get(branch_id)
                if branch is None:
                    raise ValueError(
                        f"doctor '{doctor.id}' references unknown branch '{branch_id}'"
                    )

                if doctor.specialty_id not in branch.specialty_ids:
                    raise ValueError(
                        f"doctor '{doctor.id}' practices specialty "
                        f"'{doctor.specialty_id}', which is not offered by branch "
                        f"'{branch_id}'"
                    )

        return self

    @staticmethod
    def _unique_ids(entities: list[EntityT], entity_name: str) -> set[str]:
        entities_by_id = HospitalDataset._unique_entities(entities, entity_name)
        return set(entities_by_id)

    @staticmethod
    def _unique_entities(
        entities: list[EntityT], entity_name: str
    ) -> dict[str, EntityT]:
        entities_by_id: dict[str, EntityT] = {}
        for entity in entities:
            if entity.id in entities_by_id:
                raise ValueError(f"duplicate {entity_name} id '{entity.id}'")
            entities_by_id[entity.id] = entity
        return entities_by_id


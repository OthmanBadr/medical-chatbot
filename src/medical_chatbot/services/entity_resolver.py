"""Resolve flexible human names to canonical hospital entities."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Generic, TypeVar

from medical_chatbot.domain import Branch, Doctor, Specialty
from medical_chatbot.services.hospital_directory import HospitalDirectory


EntityT = TypeVar("EntityT", Branch, Specialty, Doctor)


class ResolutionStatus(StrEnum):
    MISSING = "missing"
    NOT_FOUND = "not_found"
    RESOLVED = "resolved"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True, slots=True)
class EntityResolution(Generic[EntityT]):
    """The candidates and outcome of resolving one human-provided name."""

    query: str | None
    status: ResolutionStatus
    matches: tuple[EntityT, ...] = ()

    @property
    def value(self) -> EntityT | None:
        if self.status is ResolutionStatus.RESOLVED:
            return self.matches[0]
        return None

    @classmethod
    def from_matches(
        cls,
        query: str | None,
        matches: list[EntityT],
    ) -> "EntityResolution[EntityT]":
        if query is None or not query.strip():
            return cls(query=query, status=ResolutionStatus.MISSING)
        if not matches:
            return cls(query=query, status=ResolutionStatus.NOT_FOUND)
        if len(matches) == 1:
            return cls(
                query=query,
                status=ResolutionStatus.RESOLVED,
                matches=tuple(matches),
            )
        return cls(
            query=query,
            status=ResolutionStatus.AMBIGUOUS,
            matches=tuple(matches),
        )


class HospitalEntityResolver:
    """Translate bilingual names and common specialty aliases into entities."""

    SPECIALTY_ALIASES = {
        "cardiologist": "Cardiology",
        "heart": "Cardiology",
        "طبيب قلب": "طب القلب",
        "القلب": "طب القلب",
        "neurologist": "Neurology",
        "nerve": "Neurology",
        "طبيب أعصاب": "طب الأعصاب",
        "الأعصاب": "طب الأعصاب",
        "dermatologist": "Dermatology",
        "skin": "Dermatology",
        "طبيب جلدية": "الأمراض الجلدية",
        "الجلدية": "الأمراض الجلدية",
    }

    def __init__(self, directory: HospitalDirectory) -> None:
        self._directory = directory

    def resolve_branch(self, name: str | None) -> EntityResolution[Branch]:
        matches = [] if name is None else self._directory.find_branches(name)
        return EntityResolution.from_matches(name, matches)

    def resolve_specialty(
        self,
        name: str | None,
    ) -> EntityResolution[Specialty]:
        if name is None:
            return EntityResolution.from_matches(name, [])
        lookup_name = self.SPECIALTY_ALIASES.get(name.casefold(), name)
        matches = self._directory.find_specialties(lookup_name)
        return EntityResolution.from_matches(name, matches)

    def resolve_doctor(
        self,
        name: str | None,
        *,
        branch_id: str | None = None,
        specialty_id: str | None = None,
    ) -> EntityResolution[Doctor]:
        if name is None:
            return EntityResolution.from_matches(name, [])

        try:
            matches = self._directory.find_doctors(name)
        except ValueError:  # e.g. only a title such as "Dr."
            return EntityResolution.from_matches(None, [])
        if branch_id is not None:
            matches = [doctor for doctor in matches if branch_id in doctor.branch_ids]
        if specialty_id is not None:
            matches = [
                doctor
                for doctor in matches
                if doctor.specialty_id == specialty_id
            ]
        return EntityResolution.from_matches(name, matches)


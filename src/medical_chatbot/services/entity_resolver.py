"""Resolve flexible human names to canonical hospital entities."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Generic, TypeVar

from medical_chatbot.domain import Branch, Doctor, Specialty
from medical_chatbot.knowledge.bm25 import analyze
from medical_chatbot.services.hospital_directory import (
    EntityNotFoundError,
    HospitalDirectory,
)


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

    # Words people use for each specialty, in English and Arabic (including
    # dialect). They are normalized and stemmed like search text, so plurals
    # ("cardiologists") and prefixes ("القلب") match too.
    SPECIALTY_TERMS = {
        "specialty_general_medicine": (
            "general", "family", "gp", "internal", "internist",
            "عام", "باطنة", "باطني", "ممارس",
        ),
        "specialty_cardiology": (
            "cardiology", "cardiologist", "cardiac", "heart", "قلب",
        ),
        "specialty_neurology": (
            "neurology", "neurologist", "neuro", "nerve", "brain", "أعصاب", "مخ",
        ),
        "specialty_orthopedics": (
            "orthopedics", "orthopaedics", "orthopedic", "orthopedist",
            "bone", "joint", "عظام", "عظم", "مفاصل",
        ),
        "specialty_dermatology": (
            "dermatology", "dermatologist", "skin", "جلدية", "جلد",
        ),
        "specialty_pediatrics": (
            "pediatrics", "paediatrics", "pediatrician", "paediatrician",
            "children", "child", "kids", "أطفال",
        ),
        "specialty_ent": (
            "ent", "ear", "nose", "throat", "otolaryngology", "أنف", "أذن", "حنجرة",
        ),
        "specialty_gastroenterology": (
            "gastroenterology", "gastroenterologist", "gastro", "stomach",
            "digestive", "هضمي", "معدة",
        ),
    }

    # Words that say "a doctor" without saying which kind.
    GENERIC_DOCTOR_WORDS = (
        "doctor", "doctors", "dr", "physician", "specialist", "specialty",
        "department", "clinic",
        "دكتور", "دكتورة", "دكاترة", "طبيب", "طبيبة", "أطباء", "أخصائي",
        "تخصص", "قسم", "عيادة",
    )

    def __init__(self, directory: HospitalDirectory) -> None:
        self._directory = directory
        self._generic_terms = {
            term for word in self.GENERIC_DOCTOR_WORDS for term in analyze(word)
        }
        self._specialty_terms = {
            specialty_id: {term for word in words for term in analyze(word)}
            for specialty_id, words in self.SPECIALTY_TERMS.items()
        }

    def resolve_branch(self, name: str | None) -> EntityResolution[Branch]:
        matches = [] if name is None else self._directory.find_branches(name)
        return EntityResolution.from_matches(name, matches)

    def resolve_specialty(
        self,
        name: str | None,
    ) -> EntityResolution[Specialty]:
        if name is None:
            return EntityResolution.from_matches(name, [])
        # Whole words first: a name fragment like "ent" would also match
        # "gastroENTerology".
        matches = self._specialties_by_terms(name)
        if not matches:
            matches = self._directory.find_specialties(name)
        return EntityResolution.from_matches(name, matches)

    def _specialties_by_terms(self, name: str) -> list[Specialty]:
        """Specialties whose terms the name mentions most often."""
        query_terms = set(analyze(name)) - self._generic_terms
        if not query_terms:
            return []
        scores: dict[str, int] = {}
        for specialty_id, terms in self._specialty_terms.items():
            hits = len(query_terms & terms)
            if hits:
                scores[specialty_id] = hits
        if not scores:
            return []
        best = max(scores.values())
        matches = []
        for specialty_id, score in scores.items():
            if score != best:
                continue
            try:
                matches.append(self._directory.get_specialty(specialty_id))
            except EntityNotFoundError:
                continue  # a term table entry for a specialty not in the data
        return matches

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


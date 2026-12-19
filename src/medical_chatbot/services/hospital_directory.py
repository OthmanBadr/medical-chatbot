"""Deterministic queries over validated hospital directory data."""

import unicodedata
from pathlib import Path

from medical_chatbot.data import load_hospital_dataset
from medical_chatbot.domain import Branch, Doctor, Hospital, HospitalDataset, Specialty
from medical_chatbot.domain.models import DomainModel


class EntityNotFoundError(LookupError):
    """Raised when a requested hospital entity does not exist."""


class InvalidBookingError(ValueError):
    """Raised when a doctor cannot be booked at the requested branch."""


class BookingDetails(DomainModel):
    """Verified entities required to continue an appointment booking."""

    hospital: Hospital
    branch: Branch
    specialty: Specialty
    doctor: Doctor


class HospitalDirectory:
    """Provide exact, non-generative lookups over a hospital dataset."""

    def __init__(self, dataset: HospitalDataset) -> None:
        self._dataset = dataset
        self._hospitals = {hospital.id: hospital for hospital in dataset.hospitals}
        self._branches = {branch.id: branch for branch in dataset.branches}
        self._specialties = {
            specialty.id: specialty for specialty in dataset.specialties
        }
        self._doctors = {doctor.id: doctor for doctor in dataset.doctors}

    @classmethod
    def from_json(cls, path: str | Path) -> "HospitalDirectory":
        """Build a directory from a validated UTF-8 JSON dataset."""
        return cls(load_hospital_dataset(path))

    def list_branches(self) -> list[Branch]:
        """Return all branches ordered by English display name."""
        return sorted(self._branches.values(), key=lambda branch: branch.name.en)

    def list_specialties(self, branch_id: str | None = None) -> list[Specialty]:
        """Return every specialty, or only those offered at one branch."""
        if branch_id is None:
            specialties = self._specialties.values()
        else:
            branch = self._get_branch(branch_id)
            specialties = (
                self._specialties[specialty_id]
                for specialty_id in branch.specialty_ids
            )

        return sorted(specialties, key=lambda specialty: specialty.name.en)

    def list_doctors(
        self,
        branch_id: str | None = None,
        specialty_id: str | None = None,
    ) -> list[Doctor]:
        """Filter doctors by branch, specialty, both, or neither."""
        if branch_id is not None:
            self._get_branch(branch_id)
        if specialty_id is not None:
            self._get_specialty(specialty_id)

        doctors = self._doctors.values()
        if branch_id is not None:
            doctors = (
                doctor for doctor in doctors if branch_id in doctor.branch_ids
            )
        if specialty_id is not None:
            doctors = (
                doctor
                for doctor in doctors
                if doctor.specialty_id == specialty_id
            )

        return sorted(doctors, key=lambda doctor: doctor.name.en)

    def find_doctors(self, name_query: str) -> list[Doctor]:
        """Find doctors by a case-insensitive English or Arabic name fragment."""
        normalized_query = self._normalize(name_query)
        if not normalized_query:
            raise ValueError("doctor name query cannot be empty")

        matches = [
            doctor
            for doctor in self._doctors.values()
            if normalized_query in self._normalize(doctor.name.en)
            or normalized_query in self._normalize(doctor.name.ar)
        ]
        return sorted(matches, key=lambda doctor: doctor.name.en)

    def get_booking_details(
        self,
        doctor_id: str,
        branch_id: str,
    ) -> BookingDetails:
        """Return verified booking entities for a doctor at a branch."""
        doctor = self._get_doctor(doctor_id)
        branch = self._get_branch(branch_id)

        if branch_id not in doctor.branch_ids:
            raise InvalidBookingError(
                f"doctor '{doctor_id}' does not work at branch '{branch_id}'"
            )

        return BookingDetails(
            hospital=self._hospitals[branch.hospital_id],
            branch=branch,
            specialty=self._specialties[doctor.specialty_id],
            doctor=doctor,
        )

    def _get_branch(self, branch_id: str) -> Branch:
        try:
            return self._branches[branch_id]
        except KeyError as exc:
            raise EntityNotFoundError(f"unknown branch '{branch_id}'") from exc

    def _get_specialty(self, specialty_id: str) -> Specialty:
        try:
            return self._specialties[specialty_id]
        except KeyError as exc:
            raise EntityNotFoundError(f"unknown specialty '{specialty_id}'") from exc

    def _get_doctor(self, doctor_id: str) -> Doctor:
        try:
            return self._doctors[doctor_id]
        except KeyError as exc:
            raise EntityNotFoundError(f"unknown doctor '{doctor_id}'") from exc

    @staticmethod
    def _normalize(value: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


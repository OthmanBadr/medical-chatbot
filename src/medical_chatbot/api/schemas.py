"""Typed request and response contracts for hospital-directory actions."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from medical_chatbot.domain import Branch, Doctor, Hospital, Specialty


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HealthResponse(ApiModel):
    status: Literal["ok"] = "ok"


class BranchListResponse(ApiModel):
    action: Literal["list_branches"] = "list_branches"
    branches: list[Branch]


class SpecialtyListResponse(ApiModel):
    action: Literal["list_specialties"] = "list_specialties"
    branch_id: str
    specialties: list[Specialty]


class DoctorListResponse(ApiModel):
    action: Literal["list_doctors"] = "list_doctors"
    branch_id: str | None
    specialty_id: str | None
    doctors: list[Doctor]


class BookingResolveRequest(ApiModel):
    doctor_id: str
    branch_id: str


class BookingActionResponse(ApiModel):
    action: Literal["book_appointment"] = "book_appointment"
    status: Literal["ready"] = "ready"
    hospital: Hospital
    branch: Branch
    specialty: Specialty
    doctor: Doctor


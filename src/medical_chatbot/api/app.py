"""FastAPI application exposing deterministic hospital actions."""

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

from medical_chatbot.chat import ChatRequest, ChatResponse
from medical_chatbot.api.schemas import (
    BookingActionResponse,
    BookingResolveRequest,
    BranchListResponse,
    DoctorListResponse,
    HealthResponse,
    SpecialtyListResponse,
)
from medical_chatbot.services import (
    EntityNotFoundError,
    HospitalDirectory,
    InvalidBookingError,
)
from medical_chatbot.workflow import ChatWorkflow


DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "hospital"
    / "hospital_dataset.json"
)


def create_app(
    directory: HospitalDirectory | None = None,
    workflow: ChatWorkflow | None = None,
) -> FastAPI:
    """Create an API application with an injectable hospital directory."""
    hospital_directory = directory or HospitalDirectory.from_json(DEFAULT_DATASET_PATH)
    application = FastAPI(
        title="Al Raya Medical Chatbot API",
        version="0.1.0",
        description="Bilingual hospital directory and booking action API.",
    )

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse()

    @application.get(
        "/api/v1/branches",
        response_model=BranchListResponse,
        tags=["hospital directory"],
    )
    def list_branches() -> BranchListResponse:
        return BranchListResponse(branches=hospital_directory.list_branches())

    @application.get(
        "/api/v1/branches/{branch_id}/specialties",
        response_model=SpecialtyListResponse,
        tags=["hospital directory"],
    )
    def list_specialties(branch_id: str) -> SpecialtyListResponse:
        try:
            specialties = hospital_directory.list_specialties(branch_id)
        except EntityNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return SpecialtyListResponse(
            branch_id=branch_id,
            specialties=specialties,
        )

    @application.get(
        "/api/v1/doctors",
        response_model=DoctorListResponse,
        tags=["hospital directory"],
    )
    def list_doctors(
        branch_id: str | None = Query(default=None),
        specialty_id: str | None = Query(default=None),
        name: str | None = Query(default=None, min_length=1),
    ) -> DoctorListResponse:
        try:
            doctors = hospital_directory.list_doctors(
                branch_id=branch_id,
                specialty_id=specialty_id,
            )
            if name is not None:
                matching_ids = {
                    doctor.id for doctor in hospital_directory.find_doctors(name)
                }
                doctors = [doctor for doctor in doctors if doctor.id in matching_ids]
        except EntityNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return DoctorListResponse(
            branch_id=branch_id,
            specialty_id=specialty_id,
            doctors=doctors,
        )

    @application.post(
        "/api/v1/chat",
        response_model=ChatResponse,
        tags=["chat"],
    )
    def chat(request: ChatRequest) -> ChatResponse:
        if workflow is None:
            raise HTTPException(
                status_code=503,
                detail="chat workflow is not configured",
            )
        return workflow.invoke(request)

    @application.post(
        "/api/v1/bookings/resolve",
        response_model=BookingActionResponse,
        tags=["booking"],
    )
    def resolve_booking(request: BookingResolveRequest) -> BookingActionResponse:
        try:
            details = hospital_directory.get_booking_details(
                doctor_id=request.doctor_id,
                branch_id=request.branch_id,
            )
        except EntityNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except InvalidBookingError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return BookingActionResponse(**details.model_dump())

    return application


app = create_app()


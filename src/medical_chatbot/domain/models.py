"""Validated models for the fictional hospital directory."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator


EntityId = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=3,
        pattern=r"^[a-z0-9_]+$",
    ),
]

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
LanguageCode = Literal["ar", "en"]


def _require_unique(values: list[str]) -> list[str]:
    """Reject repeated relationships instead of silently accepting bad seed data."""
    if len(values) != len(set(values)):
        raise ValueError("values must be unique")
    return values


class DomainModel(BaseModel):
    """Shared validation behavior for all domain models."""

    model_config = ConfigDict(extra="forbid")


class LocalizedText(DomainModel):
    """An Arabic and English representation of the same label."""

    en: NonEmptyText
    ar: NonEmptyText


class Hospital(DomainModel):
    """A hospital group that owns one or more branches."""

    id: EntityId
    name: LocalizedText


class Specialty(DomainModel):
    """A medical specialty that may be offered at several branches."""

    id: EntityId
    name: LocalizedText


class Branch(DomainModel):
    """A physical hospital branch and the specialties it offers."""

    id: EntityId
    hospital_id: EntityId
    name: LocalizedText
    city: LocalizedText
    country: LocalizedText
    specialty_ids: list[EntityId] = Field(min_length=1)

    _validate_unique_specialties = field_validator("specialty_ids")(_require_unique)


class Doctor(DomainModel):
    """A doctor linked to one specialty and one or more branches."""

    id: EntityId
    name: LocalizedText
    specialty_id: EntityId
    branch_ids: list[EntityId] = Field(min_length=1)
    languages: list[LanguageCode] = Field(min_length=1)

    _validate_unique_branches = field_validator("branch_ids")(_require_unique)
    _validate_unique_languages = field_validator("languages")(_require_unique)


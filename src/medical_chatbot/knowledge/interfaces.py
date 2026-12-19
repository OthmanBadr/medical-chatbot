"""Contracts for retrieving grounded medical knowledge."""

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from medical_chatbot.chat import Language
from medical_chatbot.chat.contracts import NonEmptyText


class RetrievedPassage(BaseModel):
    """A medical knowledge passage returned by a retriever."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: NonEmptyText
    language: Language
    content: NonEmptyText
    topic: NonEmptyText
    keywords: list[NonEmptyText] = Field(min_length=1)
    source_url: str | None = None
    recommended_specialty_id: str | None = None


@runtime_checkable
class MedicalRetriever(Protocol):
    """Find medical knowledge relevant to one user query."""

    def retrieve(
        self,
        query: str,
        language: Language,
        limit: int = 3,
    ) -> list[RetrievedPassage]: ...


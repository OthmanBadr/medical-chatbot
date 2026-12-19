"""The hospital's bilingual medical knowledge base and its loader."""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from medical_chatbot.chat import Language
from medical_chatbot.chat.contracts import NonEmptyText
from medical_chatbot.domain import LocalizedText
from medical_chatbot.domain.models import EntityId
from medical_chatbot.knowledge.interfaces import RetrievedPassage


class KnowledgeModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LocalizedTerms(KnowledgeModel):
    """Search phrases a patient might use, in both languages."""

    en: list[NonEmptyText] = Field(min_length=1)
    ar: list[NonEmptyText] = Field(min_length=1)


class KnowledgeEntry(KnowledgeModel):
    """One approved medical topic, written in English and Arabic."""

    id: EntityId
    recommended_specialty_id: EntityId
    topic: LocalizedText
    keywords: LocalizedTerms
    content: LocalizedText
    source_url: str | None = None

    def passages(self) -> list[RetrievedPassage]:
        """Split the entry into one retrievable passage per language."""
        return [
            RetrievedPassage(
                id=f"{self.id}_{language.value}",
                language=language,
                topic=getattr(self.topic, language.value),
                content=getattr(self.content, language.value),
                keywords=getattr(self.keywords, language.value),
                source_url=self.source_url,
                recommended_specialty_id=self.recommended_specialty_id,
            )
            for language in Language
        ]


class MedicalKnowledgeBase(KnowledgeModel):
    entries: list[KnowledgeEntry] = Field(min_length=1)

    @field_validator("entries")
    @classmethod
    def require_unique_ids(cls, entries: list[KnowledgeEntry]) -> list[KnowledgeEntry]:
        ids = [entry.id for entry in entries]
        if len(ids) != len(set(ids)):
            raise ValueError("knowledge entry ids must be unique")
        return entries

    def passages(self) -> list[RetrievedPassage]:
        return [passage for entry in self.entries for passage in entry.passages()]


def load_medical_knowledge(path: str | Path) -> MedicalKnowledgeBase:
    """Read a UTF-8 JSON file and validate the complete knowledge base."""
    knowledge_path = Path(path)
    try:
        raw_data = json.loads(knowledge_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in medical knowledge '{knowledge_path}': {exc.msg}"
        ) from exc
    return MedicalKnowledgeBase.model_validate(raw_data)

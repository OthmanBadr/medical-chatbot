"""Embedders backed by a model server, plus a disk cache for passages."""

import hashlib
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path

from medical_chatbot.llm.openai_compatible import OpenAICompatibleClient

from medical_chatbot.knowledge.dense import Embedder


logger = logging.getLogger(__name__)

# Qwen3-Embedding expects a task instruction on queries and none on documents.
# Measured on this knowledge base, it raised the scores of correct matches
# (e.g. 0.59 -> 0.69) without raising unrelated questions.
QWEN3_QUERY_INSTRUCTION = (
    "Instruct: Given a patient's message, retrieve medical guidance passages "
    "that address it\nQuery:"
)


class ModelServerEmbedder:
    """Embed text through the model server's ``/embeddings`` endpoint."""

    def __init__(
        self,
        client: OpenAICompatibleClient,
        model: str,
        *,
        query_instruction: str = "",
        batch_size: int = 32,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self._client = client
        self._model = model
        self._query_instruction = query_instruction
        self._batch_size = batch_size

    @property
    def model(self) -> str:
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            vectors.extend(self._client.embed(model=self._model, texts=batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed(
            model=self._model,
            texts=[f"{self._query_instruction}{text}"],
        )[0]


class CachedEmbedder:
    """Reuse passage vectors across restarts; queries always go to the model.

    Entries are keyed by a hash of the namespace (the embedding model) and the
    exact text, so editing a passage or changing the model re-embeds only
    what changed. A damaged cache file is ignored and rebuilt.
    """

    def __init__(self, inner: Embedder, path: str | Path, *, namespace: str) -> None:
        self._inner = inner
        self._path = Path(path)
        self._namespace = namespace

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        cache = self._load()
        keys = [self._key(text) for text in texts]
        missing = [i for i, key in enumerate(keys) if key not in cache]
        if missing:
            new_vectors = self._inner.embed_documents([texts[i] for i in missing])
            if len(new_vectors) != len(missing):
                raise ValueError("embedder returned the wrong number of vectors")
            for index, vector in zip(missing, new_vectors):
                cache[keys[index]] = vector
            self._save(cache)
        return [cache[key] for key in keys]

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text)

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self._namespace}\0{text}".encode()).hexdigest()

    def _load(self) -> dict[str, list[float]]:
        if not self._path.exists():
            return {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("cache root is not an object")
            return data
        except (OSError, ValueError) as exc:
            logger.warning("ignoring unreadable embedding cache %s: %s", self._path, exc)
            return {}

    def _save(self, cache: dict[str, list[float]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_suffix(".tmp")
        temporary.write_text(json.dumps(cache), encoding="utf-8")
        os.replace(temporary, self._path)

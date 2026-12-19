"""HTTP client for model servers that speak the OpenAI-compatible API.

Ollama (laptop, CPU) and vLLM (GPU) both expose ``/v1/chat/completions``
and ``/v1/embeddings``, so one client serves every environment; only the
base URL changes. "OpenAI-compatible" names the request format: nothing is
sent to OpenAI.
"""

import copy
import json
from collections.abc import Sequence
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError


T = TypeVar("T", bound=BaseModel)

ChatMessage = dict[str, str]


class ModelServerError(RuntimeError):
    """The model server failed, timed out, or returned an unusable reply."""


class ModelOutputError(ModelServerError):
    """The model replied, but its output does not match the contract."""


def strict_json_schema(output_type: type[BaseModel]) -> dict[str, Any]:
    """JSON schema in which every property is required (but may be null).

    With optional properties the model returns valid JSON that silently
    leaves fields out; requiring every key makes it decide each one,
    writing ``null`` when the message does not mention it.
    """
    schema = copy.deepcopy(output_type.model_json_schema())

    def require_all(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"])
            for value in node.values():
                require_all(value)
        elif isinstance(node, list):
            for value in node:
                require_all(value)

    require_all(schema)
    return schema


class OpenAICompatibleClient:
    """Minimal synchronous client for chat completions and embeddings."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def complete_json(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessage],
        output_type: type[T],
        max_tokens: int = 512,
    ) -> T:
        """Generate output constrained to, and validated against, a model."""
        content = self._complete(
            {
                "model": model,
                "messages": list(messages),
                "temperature": 0,
                "max_tokens": max_tokens,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": output_type.__name__,
                        "strict": True,
                        "schema": strict_json_schema(output_type),
                    },
                },
            }
        )
        try:
            return output_type.model_validate_json(content)
        except ValidationError as exc:
            raise ModelOutputError(
                f"model output does not match {output_type.__name__}: {exc}"
            ) from exc

    def complete_text(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessage],
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        """Generate free text, such as a conversational answer."""
        content = self._complete(
            {
                "model": model,
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        ).strip()
        if not content:
            raise ModelOutputError("model returned an empty answer")
        return content

    def embed(self, *, model: str, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts, returning vectors in the same order as the input."""
        if not texts:
            return []
        body = self._post("/embeddings", {"model": model, "input": list(texts)})
        try:
            items = sorted(body["data"], key=lambda item: item["index"])
            vectors = [list(map(float, item["embedding"])) for item in items]
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelServerError(f"malformed embeddings response: {exc}") from exc
        if len(vectors) != len(texts):
            raise ModelServerError(
                f"expected {len(texts)} embeddings, received {len(vectors)}"
            )
        return vectors

    def _complete(self, payload: dict[str, Any]) -> str:
        body = self._post("/chat/completions", payload)
        try:
            choice = body["choices"][0]
            content = choice["message"]["content"] or ""
            finish_reason = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelServerError(f"malformed completion response: {exc}") from exc
        if finish_reason == "length":
            raise ModelOutputError(
                "model output was cut off by max_tokens; the reply is incomplete"
            )
        return content

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._http.post(path, json=payload)
        except httpx.HTTPError as exc:
            raise ModelServerError(f"model server unreachable: {exc}") from exc
        if response.status_code != 200:
            raise ModelServerError(
                f"model server returned HTTP {response.status_code}: "
                f"{response.text[:300]}"
            )
        try:
            return response.json()
        except json.JSONDecodeError as exc:
            raise ModelServerError("model server returned non-JSON content") from exc

import json

import httpx
import pytest
from pydantic import BaseModel

from medical_chatbot.llm.openai_compatible import (
    ModelOutputError,
    ModelServerError,
    OpenAICompatibleClient,
    strict_json_schema,
)


class Inner(BaseModel):
    note: str | None = None


class Outer(BaseModel):
    name: str
    nickname: str | None = None
    inner: Inner


def completion(content: str, finish_reason: str = "stop") -> dict:
    return {
        "choices": [
            {"message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}
        ]
    }


def client_for(handler) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        "http://model-server/v1",
        api_key="local-secret",
        transport=httpx.MockTransport(handler),
    )


def test_strict_schema_requires_every_property_at_every_level() -> None:
    schema = strict_json_schema(Outer)

    assert set(schema["required"]) == {"name", "nickname", "inner"}
    assert schema["$defs"]["Inner"]["required"] == ["note"]


def test_complete_json_sends_schema_and_returns_validated_model() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200, json=completion('{"name": "Sarah", "nickname": null, "inner": {"note": null}}')
        )

    result = client_for(handler).complete_json(
        model="qwen", messages=[{"role": "user", "content": "hi"}], output_type=Outer
    )

    assert result == Outer(name="Sarah", inner=Inner())
    assert seen["path"] == "/v1/chat/completions"
    assert seen["auth"] == "Bearer local-secret"
    response_format = seen["body"]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["schema"]["required"] == ["name", "nickname", "inner"]
    assert seen["body"]["temperature"] == 0


def test_complete_json_rejects_output_that_breaks_the_contract() -> None:
    client = client_for(lambda request: httpx.Response(200, json=completion('{"nickname": "x"}')))

    with pytest.raises(ModelOutputError, match="Outer"):
        client.complete_json(model="qwen", messages=[], output_type=Outer)


def test_truncated_output_is_an_error_not_a_partial_answer() -> None:
    client = client_for(
        lambda request: httpx.Response(200, json=completion("The answer is", "length"))
    )

    with pytest.raises(ModelOutputError, match="cut off"):
        client.complete_text(model="qwen", messages=[])


def test_empty_text_answer_is_an_error() -> None:
    client = client_for(lambda request: httpx.Response(200, json=completion("   ")))

    with pytest.raises(ModelOutputError, match="empty"):
        client.complete_text(model="qwen", messages=[])


def test_server_error_status_raises_model_server_error() -> None:
    client = client_for(lambda request: httpx.Response(500, text="model not loaded"))

    with pytest.raises(ModelServerError, match="HTTP 500"):
        client.complete_text(model="qwen", messages=[])


def test_unreachable_server_raises_model_server_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(ModelServerError, match="unreachable"):
        client_for(handler).complete_text(model="qwen", messages=[])


def test_embed_returns_vectors_in_input_order() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            },
        )

    vectors = client_for(handler).embed(model="embed", texts=["first", "second"])

    assert vectors == [[1.0, 0.0], [0.0, 1.0]]


def test_embed_rejects_a_missing_vector() -> None:
    client = client_for(
        lambda request: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})
    )

    with pytest.raises(ModelServerError, match="expected 2"):
        client.embed(model="embed", texts=["a", "b"])


def test_embed_of_nothing_makes_no_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    assert client_for(handler).embed(model="embed", texts=[]) == []

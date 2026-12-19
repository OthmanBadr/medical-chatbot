import hashlib
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from medical_chatbot.bootstrap import create_production_app
from medical_chatbot.config import Settings


def test_settings_default_to_local_ollama() -> None:
    settings = Settings.from_env({})

    assert settings.llm_base_url == "http://localhost:11434/v1"
    assert settings.chat_model == "qwen3:4b-instruct-2507-q8_0"
    assert settings.use_triage_model is True
    assert settings.knowledge_base_path.name == "medical_knowledge.json"


def test_settings_read_environment_overrides() -> None:
    settings = Settings.from_env(
        {
            "LLM_BASE_URL": "http://gpu:8000/v1",
            "LLM_API_KEY": "local-secret",
            "CHAT_MODEL": "Qwen/Qwen3-8B",
            "LLM_TIMEOUT_SECONDS": "30",
            "USE_TRIAGE_MODEL": "false",
            "MIN_SIMILARITY": "0.4",
        }
    )

    assert settings.llm_base_url == "http://gpu:8000/v1"
    assert settings.llm_api_key == "local-secret"
    assert settings.chat_model == "Qwen/Qwen3-8B"
    assert settings.request_timeout == 30.0
    assert settings.use_triage_model is False
    assert settings.min_similarity == 0.4


@pytest.mark.parametrize("name, value", [("LLM_TIMEOUT_SECONDS", "soon"), ("USE_TRIAGE_MODEL", "maybe")])
def test_settings_reject_malformed_values(name: str, value: str) -> None:
    with pytest.raises(ValueError, match=name):
        Settings.from_env({name: value})


class FakeModelServer:
    """Answers each structured request by its schema name."""

    def __init__(self) -> None:
        self.schemas: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": i, "embedding": self._vector(text)}
                        for i, text in enumerate(body["input"])
                    ]
                },
            )
        name = body["response_format"]["json_schema"]["name"]
        self.schemas.append(name)
        replies = {
            "_TriageAssessment": {
                "level": "clear", "warning_signs": [], "negated_signs": [], "reason": "none",
            },
            "_IntentExtraction": {
                "intent": "list_doctors",
                "branch_name": "Riyadh",
                "specialty_name": "cardiologists",
                "doctor_name": None,
            },
        }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps(replies[name])}, "finish_reason": "stop"}
                ]
            },
        )

    @staticmethod
    def _vector(text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [byte / 255 for byte in digest[:8]]


def test_production_app_answers_through_the_model_server(tmp_path: Path) -> None:
    server = FakeModelServer()
    app = create_production_app(
        Settings(cache_dir=tmp_path), transport=httpx.MockTransport(server)
    )

    response = TestClient(app).post(
        "/api/v1/chat",
        json={"session_id": "session_e2e", "message": "Who are the cardiologists at the Riyadh branch?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "action"
    assert body["action"] == "list_doctors"
    assert [doctor["id"] for doctor in body["data"]["doctors"]] == ["doctor_layla_nasser"]
    assert server.schemas == ["_TriageAssessment", "_IntentExtraction"]
    assert (tmp_path / "embeddings.json").exists()

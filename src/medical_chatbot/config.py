"""Runtime settings, read from environment variables.

Every value has a default for local development with Ollama, so
``uvicorn ... --factory`` works with no configuration. On a GPU machine,
point ``LLM_BASE_URL`` at vLLM and change the model names.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str | None = None
    chat_model: str = "qwen3:4b-instruct-2507-q8_0"
    embedding_model: str = "qwen3-embedding:0.6b"
    request_timeout: float = 180.0
    use_triage_model: bool = True
    # One extra model call per medical answer: drop passages that only share
    # words with the question ("burned my hand" -> heartburn).
    use_relevance_check: bool = True
    # Calibrated for qwen3-embedding:0.6b on this knowledge base: correct
    # Arabic dialect matches scored from 0.39, unrelated questions up to 0.31.
    min_similarity: float = 0.35
    # Speech-to-text for voice input. "small" runs on a laptop CPU; on a GPU,
    # "large-v3-turbo" is more accurate, especially for Arabic.
    whisper_model: str = "small"
    data_dir: Path = field(default=PROJECT_ROOT / "data")
    cache_dir: Path = field(default=PROJECT_ROOT / ".cache")

    @property
    def hospital_dataset_path(self) -> Path:
        return self.data_dir / "hospital" / "hospital_dataset.json"

    @property
    def knowledge_base_path(self) -> Path:
        return self.data_dir / "knowledge_base" / "medical_knowledge.json"

    @property
    def safety_rules_path(self) -> Path:
        return self.data_dir / "knowledge_base" / "safety_rules.json"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env
        defaults = cls()

        def text(name: str, default: str) -> str:
            value = env.get(name, "").strip()
            return value or default

        def number(name: str, default: float) -> float:
            value = env.get(name, "").strip()
            if not value:
                return default
            try:
                return float(value)
            except ValueError as exc:
                raise ValueError(f"{name} must be a number, got {value!r}") from exc

        def flag(name: str, default: bool) -> bool:
            value = env.get(name, "").strip().lower()
            if not value:
                return default
            if value in {"1", "true", "yes", "on"}:
                return True
            if value in {"0", "false", "no", "off"}:
                return False
            raise ValueError(f"{name} must be true or false, got {value!r}")

        return cls(
            llm_base_url=text("LLM_BASE_URL", defaults.llm_base_url),
            llm_api_key=env.get("LLM_API_KEY", "").strip() or None,
            chat_model=text("CHAT_MODEL", defaults.chat_model),
            embedding_model=text("EMBEDDING_MODEL", defaults.embedding_model),
            request_timeout=number("LLM_TIMEOUT_SECONDS", defaults.request_timeout),
            use_triage_model=flag("USE_TRIAGE_MODEL", defaults.use_triage_model),
            use_relevance_check=flag(
                "USE_RELEVANCE_CHECK", defaults.use_relevance_check
            ),
            min_similarity=number("MIN_SIMILARITY", defaults.min_similarity),
            whisper_model=text("WHISPER_MODEL", defaults.whisper_model),
            data_dir=Path(text("DATA_DIR", str(defaults.data_dir))),
            cache_dir=Path(text("CACHE_DIR", str(defaults.cache_dir))),
        )

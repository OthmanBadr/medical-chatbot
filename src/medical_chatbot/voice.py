"""Speech-to-text for voice input, with an open-weight Whisper model.

Voice is only an input method: the transcript is sent to the same chat API as
typed text, so safety triage, retrieval and booking work unchanged.

Needs ``pip install -e ".[voice]"`` (faster-whisper). The model downloads from
Hugging Face on first use and runs on CPU or GPU.
"""

import logging
from collections.abc import Callable, Iterable
from typing import Any, Protocol

SUPPORTED_LANGUAGES = ("ar", "en")
"""The chatbot answers in Arabic or English, so speech is read as one of them."""

logger = logging.getLogger(__name__)


class SpeechTranscriber(Protocol):
    def transcribe(self, audio_path: str) -> str: ...


class WhisperTranscriber:
    """Transcribe a recording with faster-whisper.

    Whisper detects the language itself. Short or unclear recordings are
    sometimes detected as a third language (Egyptian Arabic as Persian or
    Urdu, for example), which produces a transcript in the wrong script. When
    that happens, the recording is transcribed again in whichever of Arabic
    and English Whisper found more likely.

    If the GPU's CUDA libraries are missing (as on some Colab images, where
    faster-whisper cannot find ``libcublas``), it switches to the CPU once and
    carries on there.
    """

    def __init__(
        self,
        model_size: str = "small",
        *,
        device: str = "auto",
        compute_type: str = "auto",
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._model_factory = model_factory
        self._model = None

    def _load(self):
        # Loaded on first use: it takes a few seconds and the chat should
        # start without waiting for it.
        if self._model is None:
            factory = self._model_factory
            if factory is None:
                from faster_whisper import WhisperModel  # optional dependency

                factory = WhisperModel
            self._model = factory(
                self._model_size, device=self._device, compute_type=self._compute_type
            )
        return self._model

    def transcribe(self, audio_path: str) -> str:
        try:
            return self._transcribe(audio_path)
        except RuntimeError as exc:
            if self._device == "cpu" or not _is_gpu_library_error(exc):
                raise
            logger.warning("Whisper cannot use the GPU (%s); using the CPU", exc)
            self._device, self._compute_type, self._model = "cpu", "int8", None
            return self._transcribe(audio_path)

    def _transcribe(self, audio_path: str) -> str:
        model = self._load()
        segments, info = model.transcribe(audio_path, beam_size=5, vad_filter=True)
        if info.language not in SUPPORTED_LANGUAGES:
            likely = dict(info.all_language_probs or [])
            language = max(SUPPORTED_LANGUAGES, key=lambda code: likely.get(code, 0.0))
            segments, _ = model.transcribe(
                audio_path, language=language, beam_size=5, vad_filter=True
            )
        return _join(segment.text for segment in segments)


def _is_gpu_library_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(name in message for name in ("cublas", "cudnn", "cuda"))


def _join(texts: Iterable[str]) -> str:
    return " ".join(text.strip() for text in texts if text.strip())


def whisper_available() -> bool:
    """Whether the optional voice dependency is installed."""
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True

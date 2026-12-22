from types import SimpleNamespace

import pytest

from medical_chatbot.voice import WhisperTranscriber


class FakeWhisper:
    """Stands in for faster_whisper.WhisperModel and records each call."""

    def __init__(self, *results):
        self._results = list(results)
        self.calls = []

    def __call__(self, model_size, **kwargs):  # used as the model factory
        self.loaded = (model_size, kwargs)
        return self

    def transcribe(self, audio_path, **kwargs):
        self.calls.append(kwargs)
        language, probs, texts = self._results.pop(0)
        segments = (SimpleNamespace(text=text) for text in texts)
        return segments, SimpleNamespace(language=language, all_language_probs=probs)


def test_transcript_joins_segments() -> None:
    whisper = FakeWhisper(("en", [("en", 0.9)], [" I have a headache", " since yesterday. "]))

    text = WhisperTranscriber("small", model_factory=whisper).transcribe("clip.wav")

    assert text == "I have a headache since yesterday."
    assert whisper.loaded == ("small", {"device": "auto", "compute_type": "auto"})
    assert "language" not in whisper.calls[0]  # Whisper detects it first


def test_other_detected_language_is_retried_as_arabic_or_english() -> None:
    whisper = FakeWhisper(
        ("fa", [("fa", 0.5), ("ar", 0.3), ("en", 0.1)], ["wrong script"]),
        ("ar", [("ar", 1.0)], ["عندي صداع"]),
    )

    text = WhisperTranscriber(model_factory=whisper).transcribe("clip.wav")

    assert text == "عندي صداع"
    assert whisper.calls[1]["language"] == "ar"


def test_model_loads_once() -> None:
    whisper = FakeWhisper(("en", [], ["one"]), ("en", [], ["two"]))
    transcriber = WhisperTranscriber(model_factory=whisper)

    transcriber.transcribe("a.wav")
    whisper.loaded = None
    transcriber.transcribe("b.wav")

    assert whisper.loaded is None


gr = pytest.importorskip("gradio")


def ui_functions(demo) -> dict:
    return {block_fn.fn.__name__: block_fn.fn for block_fn in demo.fns.values()}


def build(transcribe=None):
    from medical_chatbot.demo_ui import build_chat_ui

    sent = []

    def send(session_id, message):
        sent.append(message)
        return {"type": "message", "answer": "ok"}

    return build_chat_ui(send, names={}, transcribe=transcribe), sent


def test_microphone_only_when_a_transcriber_is_given() -> None:
    without, _ = build()
    with_voice, _ = build(lambda path: "hello")

    def has_audio(demo):
        return any(isinstance(block, gr.Audio) for block in demo.blocks.values())

    assert not has_audio(without)
    assert has_audio(with_voice)


def test_recording_becomes_the_message_and_failures_are_quiet() -> None:
    demo, _ = build(lambda path: f"heard {path}")
    heard = ui_functions(demo)["heard"]

    assert heard("clip.wav") == "heard clip.wav"
    assert heard(None) == ""


def test_empty_message_does_not_resend_the_previous_one() -> None:
    demo, sent = build()
    functions = ui_functions(demo)
    history = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "ok"},
    ]

    _, history = functions["add_message"]("   ", history)
    history = functions["answer"](history, "session")

    assert sent == []
    assert len(history) == 2


class GpuLibraryMissing:
    """A Whisper whose GPU run fails like Colab's missing libcublas."""

    def __init__(self):
        self.devices = []

    def __call__(self, model_size, *, device, compute_type):
        self.devices.append((device, compute_type))
        return self

    def transcribe(self, audio_path, **kwargs):
        device = self.devices[-1][0]

        def segments():
            if device != "cpu":
                raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
            yield SimpleNamespace(text="hello")

        return segments(), SimpleNamespace(language="en", all_language_probs=[])


def test_missing_gpu_libraries_fall_back_to_cpu() -> None:
    whisper = GpuLibraryMissing()
    transcriber = WhisperTranscriber(model_factory=whisper)

    assert transcriber.transcribe("clip.wav") == "hello"
    assert transcriber.transcribe("clip.wav") == "hello"
    assert whisper.devices == [("auto", "auto"), ("cpu", "int8")]


def test_other_errors_are_not_hidden() -> None:
    class Broken(FakeWhisper):
        def transcribe(self, audio_path, **kwargs):
            raise RuntimeError("unreadable file")

    with pytest.raises(RuntimeError, match="unreadable"):
        WhisperTranscriber(model_factory=Broken()).transcribe("clip.wav")

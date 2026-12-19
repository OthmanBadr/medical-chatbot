"""A browser chat window for the chatbot, built with Gradio.

The window only calls ``POST /api/v1/chat`` and formats the reply, so it shows
exactly what the API returns. Run it locally with
``python -m medical_chatbot.demo_ui`` (needs ``pip install -e ".[demo]"``), or
call :func:`build_chat_ui` from a notebook. With ``.[voice]`` installed, a
microphone turns speech into a message with Whisper.
"""

import json
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path

from medical_chatbot.chat import Language
from medical_chatbot.safety.text import detect_language

SendMessage = Callable[[str, str], dict]
"""Send ``(session_id, message)`` to the chat API and return the JSON reply."""

Transcribe = Callable[[str], str]
"""Turn the recording at a file path into text."""

THINKING = {"en": "Thinking…", "ar": "…جاري التفكير"}

URGENCY_LABELS = {
    "routine": {"en": "🟢 Routine", "ar": "🟢 عادي"},
    "soon": {"en": "🟡 See a doctor soon", "ar": "🟡 راجع الطبيب قريبًا"},
    "urgent": {"en": "🟠 Urgent: see a doctor today", "ar": "🟠 عاجل: راجع الطبيب اليوم"},
    "emergency": {"en": "🔴 EMERGENCY", "ar": "🔴 طوارئ"},
}

EXAMPLES = [
    "I've had a throbbing headache since yesterday and light bothers me",
    "ابني عنده سخونية من امبارح ومش عايز ياكل",
    "Who are the cardiologists at the Riyadh branch?",
    "عايز أحجز مع دكتورة سارة في فرع القاهرة",
    "It feels like an elephant is sitting on my chest",
    "إيه الفروع اللي عندكم؟",
]

# Each paragraph takes its direction from its first letter, so Arabic reads
# right to left and English left to right in the same conversation.
CSS = """
.message-content p, .message-content li, .message-content td {
    unicode-bidi: plaintext;
    text-align: start;
}
"""


def _name(item: dict, language: str) -> str:
    return item["name"]["ar" if language == "ar" else "en"]


Names = Mapping[str, Mapping[str, str]]
"""Display names by id, e.g. ``{"branch_cairo": {"en": "Cairo Branch", "ar": ...}}``."""

LIST_LABELS = {
    "doctors": ("Doctors", "الأطباء"),
    "specialties": ("Specialties", "التخصصات"),
    "branches": ("Branches", "الفروع"),
}


def load_names(dataset_path: str | Path) -> dict[str, dict[str, str]]:
    """Branch and specialty names from the hospital dataset, by id."""
    data = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    return {
        item["id"]: item["name"]
        for key in ("branches", "specialties")
        for item in data.get(key, [])
    }


def _doctor_line(doctor: dict, language: str, names: Names) -> str:
    """A doctor with their specialty and branches, when the names are known."""
    side = "ar" if language == "ar" else "en"
    details = []
    if doctor.get("specialty_id") in names:
        details.append(names[doctor["specialty_id"]][side])
    branches = [names[b][side] for b in doctor.get("branch_ids", []) if b in names]
    if branches:
        details.append(("، " if side == "ar" else ", ").join(branches))
    suffix = f" — {' · '.join(details)}" if details else ""
    return f"- {_name(doctor, language)}{suffix} (`{doctor['id']}`)"


def _json_block(body: dict) -> str:
    raw = json.dumps(body, ensure_ascii=False, indent=2)
    return f"<details><summary>JSON</summary>\n\n```json\n{raw}\n```\n</details>"


def render_reply(body: dict, language: str, names: Names | None = None) -> str:
    """Format one API reply as Markdown, with the raw JSON underneath.

    ``names`` lets doctor listings show specialty and branch names.
    """
    names = names or {}
    kind = body.get("type")
    arabic = language == Language.ARABIC.value

    if kind == "medical":
        label = URGENCY_LABELS.get(body["urgency"], {}).get(language, body["urgency"])
        lines = [body["answer"], "", f"**{'الأولوية' if arabic else 'Urgency'}:** {label}"]
        if body.get("sources"):
            sources = ", ".join(f"`{source}`" for source in body["sources"])
            lines.append(f"**{'المصادر' if arabic else 'Sources'}:** {sources}")
        return "\n".join(lines) + "\n\n" + _json_block(body)

    if kind == "action":
        lines = []
        data = body.get("data") or {}
        if body.get("question"):
            lines.append(body["question"])
            lines.extend(f"- {_name(option, language)}" for option in body.get("options", []))
        elif data.get("doctor"):  # a verified booking
            title = "✅ تم التحقق من الحجز" if arabic else "✅ Booking verified"
            lines.append(f"**{title}**\n")
            header = "| البند | التفاصيل |" if arabic else "| Item | Details |"
            lines.append(f"{header}\n|---|---|")
            for key, en, ar in (
                ("branch", "Branch", "الفرع"),
                ("specialty", "Specialty", "التخصص"),
                ("doctor", "Doctor", "الطبيب"),
            ):
                lines.append(f"| {ar if arabic else en} | {_name(data[key], language)} (`{data[key]['id']}`) |")
        else:
            for key in ("doctors", "specialties", "branches"):
                items = data.get(key) or []
                if not items:
                    continue
                en, ar = LIST_LABELS[key]
                where = ""
                if data.get("branch"):
                    where = (" في " if arabic else " at ") + _name(data["branch"], language)
                lines.append(f"**{ar if arabic else en}{where} ({len(items)})**\n")
                for item in items:
                    lines.append(
                        _doctor_line(item, language, names)
                        if key == "doctors"
                        else f"- {_name(item, language)} (`{item['id']}`)"
                    )
            if not lines:
                lines.append("لم أجد نتائج." if arabic else "I found no matches.")
        return "\n".join(lines) + "\n\n" + _json_block(body)

    if "answer" in body:
        return body["answer"]
    return _json_block(body)


def message_text(content) -> str:
    """Text of a chat message, which Gradio 6 may store as a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, list):
        return " ".join(message_text(part) for part in content).strip()
    return str(content)


def _new_session_id() -> str:
    return f"web_{uuid.uuid4().hex[:12]}"


def build_chat_ui(
    send: SendMessage,
    *,
    title: str = "Al Raya Medical Group assistant",
    names: Names | None = None,
    transcribe: Transcribe | None = None,
):
    """Build the Gradio app. Each browser tab gets its own chat session.

    Branch and specialty names are read from the configured hospital dataset
    unless ``names`` is given. With ``transcribe``, a microphone is shown: the
    transcript is sent like a typed message, so the patient sees what was heard.
    """
    import gradio as gr  # optional dependency, imported only when used

    if names is None:
        from medical_chatbot.config import Settings

        names = load_names(Settings.from_env().hospital_dataset_path)

    def add_message(message: str, history: list):
        """Show the patient's message at once, with a placeholder reply."""
        message = message.strip()
        if not message:
            return "", history
        thinking = THINKING["ar" if detect_language(message) is Language.ARABIC else "en"]
        return "", history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": thinking},
        ]

    def answer(history: list, session_id: str):
        """Replace the placeholder with the API's reply."""
        # Only a turn add_message just started; an empty message adds none.
        if not history or message_text(history[-1]["content"]) not in THINKING.values():
            return history
        message = message_text(history[-2]["content"])
        language = detect_language(message).value
        try:
            reply = render_reply(send(session_id, message), language, names)
        except Exception as exc:  # show the problem instead of a silent failure
            reply = f"⚠️ The chat API failed: `{exc}`"
        return history[:-1] + [{"role": "assistant", "content": reply}]

    with gr.Blocks(title=title) as demo:
        gr.Markdown(
            f"## {title}\n"
            "Describe your symptoms or ask about branches, specialties and doctors, "
            "in English or Arabic. Replies come from the same `/api/v1/chat` endpoint "
            "the app serves. **This is a demo, not medical advice.**"
        )
        session = gr.State(_new_session_id)
        chatbot = gr.Chatbot(height=520, label="Chat")
        message = gr.Textbox(placeholder="Type a message… / اكتب رسالتك…", show_label=False)
        with gr.Row():
            send_button = gr.Button("Send", variant="primary")
            reset_button = gr.Button("New conversation")
        if transcribe is not None:
            microphone = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Or speak, in English or Arabic / أو تحدّث بالعربية أو الإنجليزية",
            )
        gr.Examples(EXAMPLES, inputs=message)

        for trigger in (message.submit, send_button.click):
            trigger(add_message, [message, chatbot], [message, chatbot]).then(
                answer, [chatbot, session], chatbot
            )

        if transcribe is not None:

            def heard(audio_path: str | None) -> str:
                if not audio_path:
                    return ""
                try:
                    return transcribe(audio_path)
                except Exception as exc:  # e.g. an unreadable recording
                    gr.Warning(f"Could not transcribe the recording: {exc}")
                    return ""

            for trigger in (microphone.stop_recording, microphone.upload):
                trigger(heard, microphone, message).then(
                    add_message, [message, chatbot], [message, chatbot]
                ).then(answer, [chatbot, session], chatbot).then(
                    lambda: None, None, microphone  # clear it for the next recording
                )
        reset_button.click(lambda: ([], _new_session_id()), None, [chatbot, session])
    return demo


def main() -> None:
    """Run the chat window locally against the configured model server."""
    from fastapi.testclient import TestClient

    from medical_chatbot.bootstrap import create_production_app
    from medical_chatbot.config import Settings
    from medical_chatbot.voice import WhisperTranscriber, whisper_available

    client = TestClient(create_production_app())

    def send(session_id: str, message: str) -> dict:
        return client.post(
            "/api/v1/chat", json={"session_id": session_id, "message": message}
        ).json()

    settings = Settings.from_env()
    transcribe = None
    if whisper_available():
        transcribe = WhisperTranscriber(settings.whisper_model).transcribe
    build_chat_ui(send, transcribe=transcribe).launch(css=CSS)


if __name__ == "__main__":
    main()

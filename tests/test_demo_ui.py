from medical_chatbot.demo_ui import render_reply


def test_medical_reply_shows_answer_urgency_and_sources() -> None:
    body = {
        "type": "medical",
        "language": "en",
        "answer": "Rest in a dark room.",
        "urgency": "routine",
        "suggested_specialty_id": "specialty_neurology",
        "sources": ["migraine_en"],
    }

    text = render_reply(body, "en")

    assert text.startswith("Rest in a dark room.")
    assert "🟢 Routine" in text
    assert "`migraine_en`" in text
    assert '"suggested_specialty_id": "specialty_neurology"' in text  # raw JSON


def test_clarifying_question_lists_options_in_the_user_language() -> None:
    body = {
        "type": "action",
        "action": "book_appointment",
        "status": "needs_clarification",
        "data": None,
        "missing_fields": ["branch"],
        "question": "ما هو الفرع الذي تفضله؟",
        "options": [
            {"id": "branch_cairo", "name": {"en": "Cairo Branch", "ar": "فرع القاهرة"}}
        ],
    }

    text = render_reply(body, "ar")

    assert text.startswith("ما هو الفرع الذي تفضله؟")
    assert "- فرع القاهرة" in text


def test_verified_booking_is_a_table_with_ids() -> None:
    def entity(entity_id: str, en: str) -> dict:
        return {"id": entity_id, "name": {"en": en, "ar": en}}

    body = {
        "type": "action",
        "action": "book_appointment",
        "status": "ready",
        "data": {
            "hospital": entity("hospital_al_raya", "Al Raya"),
            "branch": entity("branch_cairo", "Cairo Branch"),
            "specialty": entity("specialty_neurology", "Neurology"),
            "doctor": entity("doctor_sarah_hassan", "Dr. Sarah Hassan"),
        },
        "missing_fields": [],
        "question": None,
        "options": [],
    }

    text = render_reply(body, "en")

    assert "✅ Booking verified" in text
    assert "| Item | Details |" in text
    assert "| Doctor | Dr. Sarah Hassan (`doctor_sarah_hassan`) |" in text


def test_empty_listing_says_so() -> None:
    body = {
        "type": "action",
        "action": "list_doctors",
        "status": "ready",
        "data": {"branch": None, "specialty": None, "doctors": []},
    }

    assert "I found no matches." in render_reply(body, "en")


def test_plain_message_is_shown_as_is() -> None:
    body = {"type": "message", "language": "en", "answer": "Hello!"}

    assert render_reply(body, "en") == "Hello!"


def test_message_text_reads_plain_and_gradio_6_content() -> None:
    from medical_chatbot.demo_ui import message_text

    assert message_text("hello") == "hello"
    assert message_text([{"type": "text", "text": "عايز أحجز"}]) == "عايز أحجز"
    assert message_text({"type": "text", "text": "hi"}) == "hi"


def test_doctor_listing_shows_count_specialty_and_branches() -> None:
    from pathlib import Path

    from medical_chatbot.demo_ui import load_names

    names = load_names(
        Path(__file__).resolve().parents[1] / "data" / "hospital" / "hospital_dataset.json"
    )
    body = {
        "type": "action",
        "action": "find_doctor",
        "status": "ready",
        "data": {
            "branch": None,
            "specialty": None,
            "doctors": [
                {
                    "id": "doctor_ahmed_mansour",
                    "name": {"en": "Dr. Ahmed Mansour", "ar": "د. أحمد منصور"},
                    "specialty_id": "specialty_general_medicine",
                    "branch_ids": ["branch_cairo", "branch_alexandria"],
                }
            ],
        },
    }

    text = render_reply(body, "en", names)

    assert "**Doctors (1)**" in text
    assert (
        "- Dr. Ahmed Mansour — General Medicine · Cairo Branch, Alexandria Branch"
        in text
    )


def test_listing_at_a_branch_says_where() -> None:
    body = {
        "type": "action",
        "action": "list_specialties",
        "status": "ready",
        "data": {
            "branch": {"id": "branch_cairo", "name": {"en": "Cairo Branch", "ar": "فرع القاهرة"}},
            "specialties": [
                {"id": "specialty_ent", "name": {"en": "ENT", "ar": "أنف وأذن"}},
            ],
        },
    }

    assert "**التخصصات في فرع القاهرة (1)**" in render_reply(body, "ar")

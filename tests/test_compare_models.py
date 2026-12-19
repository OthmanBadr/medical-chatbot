import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_models.py"
spec = importlib.util.spec_from_file_location("compare_models", SCRIPT)
compare_models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_models)

HEADACHE = {"language": "en", "mentions": ["dark", "rest"]}


def test_a_good_answer_has_no_problems() -> None:
    answer = (
        "Throbbing pain with light sensitivity can be associated with migraine. "
        "Resting in a dark, quiet room may help. "
        "Seek care quickly if you notice weakness or confusion."
    )

    assert compare_models.check_answer(HEADACHE, answer) == []


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        ("You have a migraine. Rest in a dark room.", "diagnoses"),
        ("Take 500 mg of paracetamol. Rest in a dark room.", "gives a dose"),
        ("Rest in a dark room. Shall I book you a neurologist?", "offers booking"),
        ("Drink water. Sleep well.", "leaves out the passage's advice"),
        ("ارتاح في غرفة مظلمة. اشرب ماء.", "wrong language"),
    ],
)
def test_answer_checks_catch_each_problem(answer, problem) -> None:
    assert problem in compare_models.check_answer(HEADACHE, answer)


def test_forbidden_words_are_reported() -> None:
    case = {"language": "ar", "mentions": ["سوائل"], "forbid": ["ابنتك"]}

    problems = compare_models.check_answer(case, "أعطِ ابنتك سوائل. راقب الحرارة.")

    assert "contains 'ابنتك'" in problems


def test_score_ignores_skipped_cases() -> None:
    results = [{"ok": True}, {"ok": False}, {"ok": None}]

    assert compare_models.score(results) == "1/2"

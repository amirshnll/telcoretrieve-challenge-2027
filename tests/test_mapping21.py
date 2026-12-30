from itertools import permutations
from pathlib import Path

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Q

from telco.mapping21 import Layout, Mapped, protected


def test_mapping() -> None:
    for mode in ("alpha", "front", "last", "short"):
        check_mapping(mode)


def check_mapping(mode: str) -> None:
    values = ["T2", "T1", "T10", "Timer", "T3"]
    expected = None
    for order in permutations(values):
        q = Q("id", "Which timer?", dict(zip("ABCDE", order, strict=True)))
        layout = Layout.make(q, mode, "use T10")
        if expected is None:
            expected = layout.question.options
        assert layout.question.options == expected
        for key, text in expected.items():
            assert q.options[layout.decode(key)] == text
        with pytest.raises(ValueError):
            layout.decode("X")


def test_guard() -> None:
    for text in ("All of the above", "A and C", "Both B & C", "Option A"):
        check_guard(text)


def check_guard(text: str) -> None:
    q = Q("i", "Which?", {"A": "z", "B": "a", "C": text})
    assert protected(q)
    assert Layout.make(q, "alpha", "").question == q


def test_repeated_and_truth() -> None:
    assert protected(Q("i", "Which?", {"A": "z", "B": " Z "}))
    q = Q("i", "Can this be true?", {})
    assert Layout.make(q, "alpha", "").decode("TRUE") == "TRUE"
    with pytest.raises(ValueError):
        Layout.make(q, "invalid", "")


class Fake:
    def render(self, text: str) -> str:
        return "<" + text + ">"

    def generate(self, rendered: str, labels: tuple[str, ...] = ()) -> str:
        return labels[0]


def test_once(tmp_path: Path) -> None:
    q = Q("i", "Which?", {"A": "z", "B": "a"})
    m = Mapped(Fake(), tmp_path / "log")
    plan = Layout.make(q, "alpha", "")
    m.bind(plan, "prompt")
    with pytest.raises(ValueError):
        m.bind(plan, "prompt")
    with pytest.raises(ValueError):
        m.generate("<other>", ("A", "B"))
    assert m.generate(m.render("prompt"), ("A", "B")) == "B"
    with pytest.raises(ValueError):
        m.generate("<prompt>", ("A", "B"))
    assert len((tmp_path / "log").read_text().splitlines()) == 1

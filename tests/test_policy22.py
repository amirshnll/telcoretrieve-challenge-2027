from itertools import permutations

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Q
from open_telco_rag.types import SearchResult

from telco.policy22 import Revised, Score, compose, instruction, pick


def test_preference() -> None:
    a = Score("compact", 42, 45, 9999)
    b = Score("verify", 45, 46, 10000)
    c = Score("scope", 46, 42, 9980)
    assert pick([a, b, c]) == c
    for bad in ([a, a], [b], [Score("verify", 51, 49, 9998)]):
        with pytest.raises(ValueError):
            pick(bad)


def test_logic() -> None:
    assert "exception" in instruction("Unless enabled", False, "rule", "scope")
    assert "not" in instruction("Must not send", False, "rule", "scope").lower()
    assert "literal" in instruction("Is No the flag?", False, "table", "verify")
    assert "Letter" in instruction("Choose", True, "numeric", "compact")


def test_budget() -> None:
    q = Q("x", "What?", {"A": "first", "B": "second"})
    prompt = compose(q, "raw text", "Letter only.")
    assert all(v in prompt.input_prompt for v in ("raw text", "What?", "A. first", "B. second"))
    with pytest.raises(ValueError):
        compose(q, " ", "Letter only.")


def test_invariant() -> None:
    evidence = [SearchResult("| Name | Flag |\n| --- | --- |\n| Start | No |", 0.0, {}, "Rel-19/D")]
    seen = set()
    for order in permutations(("Yes", "No", "Unknown")):
        q = Q("q", "Which Flag for Start?", dict(zip("ABC", order, strict=True)))
        layout, prompt = Revised("verify").prepare(q, evidence, 4096)
        seen.add(prompt.input_prompt)
        assert "Start = No" in prompt.input_prompt
        for key, text in layout.question.options.items():
            assert q.options[layout.decode(key)] == text
    assert len(seen) == 1

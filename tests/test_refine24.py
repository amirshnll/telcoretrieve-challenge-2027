import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.refine24 import Policy, shorten, structure


def test_window_retains_critical_tokens() -> None:
    stem = "Which receiver must transmit a signal?"
    s = "The UE must not send a request after the maximum of 20 ms unless explicitly permitted."
    out = shorten(stem, s)
    assert all(v in out for v in ("UE", "must not", "20 ms", "unless"))
    assert shorten(stem, "| one | two |") == "| one | two |"


def test_keep_response_instruction_and_full_options() -> None:
    q = Question("x", "Which one?", {"A": "Full value", "B": "Other value"})
    for mode in ("limit", "prefix", "period", "guard"):
        body = structure(q, "Support", "Letter only.", mode)
        assert all(v in body.input_prompt for v in (q.question, *q.options.values()))
        assert "Letter only" in body.input_prompt
    with pytest.raises(ValueError):
        Policy("missing")

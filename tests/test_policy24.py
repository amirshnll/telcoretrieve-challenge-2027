import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.policy24 import Policy, cue, pack, pivot


def test_short_instructions_do_not_drop_critical_direction() -> None:
    assert "different" in cue("Are [A] and [B] different? TRUE or FALSE?")
    assert "negation" in cue("Check negation. TRUE or FALSE?")
    assert cue("Letter only.") == "Letter"
    with pytest.raises(ValueError):
        Policy("missing")


def test_complete_input_under_real_budget() -> None:
    q = Question("x", "Full question?", {"A": "exact value", "B": "none"})
    prompt = pack(q, "Support.", "Letter", True)
    assert all(v in prompt.input_prompt for v in (q.question, *q.options.values()))
    with pytest.raises(ValueError):
        pack(q, " ", "Letter", False)


def test_pivot_anchors_scoped_rows() -> None:
    grid = "| Name | Rx |\n|---|---|\n| Alpha | 12 |\n| Beta | 34 |"
    stem = "In column Rx, what are the entries for Alpha and Beta respectively?"
    q = Question("x", stem, {"A": "34 / 12", "B": "12 / 34"})
    pair = pivot(q, (grid,))
    assert pair and pair.values == ("12", "34")
    assert pivot(Question("x", "It is not true that " + stem, {}), (grid,)) is None
    assert pivot(q, ()) is None

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion

from telco.language14 import intent, parse, profile


def test_release_suffix() -> None:
    ref = parse("Which “A‑B” code? (according to 3GPP Rel-19, TS 29.123-2 v19.2.0)")
    assert ref.stem == 'Which "A-B" code?'
    assert ref.citation and ref.citation.part == "-2"
    assert parse("Is the UE idle?").stem == "Is the UE idle?"
    assert (
        parse("Use TS 21.123 (according to 3GPP Rel-19, TS 22.222 v19.1.1)").stem == "Use TS 21.123"
    )
    assert "v18" in parse("Use this (according to 3GPP Rel-18, TS 22.222 v18.1.1)").stem


def test_intent_and_options() -> None:
    assert intent("How long is the timer?", {}) == "numeric"
    assert intent("Which attribute has optional presence?", {}) == "table"
    assert intent("The UE must indicate support.", {}) == "normative"
    assert intent("Which term refers to an entity?", {}) == "definition"
    assert intent("What follows in the state diagram?", {}) == "sequence"
    qs = [
        ChallengeQuestion("a", "May this work?", {}),
        ChallengeQuestion("b", "Which value?", {"A": "First", "B": "Second", "C": "Third"}),
    ]
    s = profile(qs)
    assert s["n"] == 2
    assert s["choices"] == {"0": 1, "3": 1}
    with pytest.raises(ValueError):
        profile([])

from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.semantic17 import Decision, segments
from telco.seventeen import MODES, Policy, chosen, combine, split
from telco.thirteen import Policy as Previous


def hit(s: str) -> SearchResult:
    return SearchResult(s, 0, {}, "doc")


def test_preserve_actor_mc_and_scope() -> None:
    h = hit("The AMF shall send a release notification to the UE.")
    d = Decision("entity", 0.04, (0.94,))
    q = ChallengeQuestion(
        "qid",
        "Who must send a release notification to the UE?",
        {"A": "UE", "B": "AMF", "C": "SMF"},
    )
    for mode in MODES:
        assert Policy(mode).choose(q, [h], 4096, d)[1] == Previous("focus")(q, [h], 4096)
    with pytest.raises(ValueError):
        Policy("invalid")
    with pytest.raises(ValueError):
        Policy("focused").choose(q, [], 4096, d)
    assert not chosen("Which node shall not transmit the control message?", [h.text], d, "focused")


def test_separated_evidence() -> None:
    a = "send the release message to the terminal"
    b = "provide identity information to the target cell"
    assert split("Is it (1) " + a + " and (2) " + b + "?") == [a, b]
    assert split("What is the best option?") == []
    hits = [hit("The AMF shall " + a + "."), hit("The UE shall " + b + ".")]
    assert combine([a, b], segments(hits)) == "\n".join(x.text for x in hits)
    assert not combine([a, b], segments(hits[:1]))


def test_semantic_margin_and_budget() -> None:
    line = "The network sends a release message following detachment."
    d = Decision("sequence", 0.04, (0.92,))
    q = "When does the network send a release message following detachment?"
    assert chosen(q, [line], d, "focused") == line
    assert not chosen(q, [line, line], replace(d, semantic=(0.92, 0.92)), "focused")
    row = ChallengeQuestion("r", 'Which document is cited for "Generic network functions"?', {})
    h = hit('[3] 3GPP TS 23.001: "Generic network functions".')
    decision = Decision("reference", 0.05, (0.9,))
    name, prompt = Policy("focused").choose(row, [h], 4096, decision)
    assert name == "citation" and row.question in prompt.input_prompt
    with pytest.raises(ValueError):
        Policy("focused").choose(row, [h], 1, decision)

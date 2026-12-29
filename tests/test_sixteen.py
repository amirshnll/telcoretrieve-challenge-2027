import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.sixteen import MODES, Policy, subject
from telco.transfer15 import Conservative


def test_claim_parts() -> None:
    assert subject("The SMF has to send the notice.", "entity") == "SMF"
    assert subject("The specification requires the AMF to send the notice.", "entity") == "AMF"
    assert subject("The term NR service refers to the first service.", "definition") == "NR service"
    assert subject("Which term refers to an entity?", "definition") == ""
    assert not subject("Some vague action", "table")


def test_preserved() -> None:
    h = SearchResult(
        "The AMF shall send a release notification to the UE.", 0, {}, "Rel-19/file::1"
    )
    for s in (
        "The UE must not send a release notification to the UE.",
        "The UE ____ send it.",
        'The term "UE" refers to "a device".',
    ):
        q = ChallengeQuestion("qid", s, {})
        for mode in MODES:
            assert Policy(mode)(q, [h], 4096) == Conservative("compact")(q, [h], 4096)
    with pytest.raises(ValueError):
        Policy("unknown")
    with pytest.raises(ValueError):
        Policy("anchor")(q, [], 4096)


def test_prompt_only() -> None:
    h = SearchResult(
        "The AMF shall send a release notification to the UE.", 0, {}, "Rel-19/file::1"
    )
    q = ChallengeQuestion("q", "The SMF has to transmit a release notification to the UE.", {})
    name, p = Policy("anchor").choose(q, [h], 4096)
    assert name == "align_entity" and "Source: AMF\nClaim: SMF" in p.input_prompt
    assert q.question in p.input_prompt and h.text in p.input_prompt
    assert "Claim:" not in Policy("direct")(q, [h], 4096).input_prompt
    with pytest.raises(ValueError):
        Policy("anchor")(q, [h], 2)
    q = ChallengeQuestion(
        "q",
        "Who has to transmit a release notification to the UE?",
        {"A": "SMF", "B": "AMF", "C": "UE"},
    )
    assert all(v in Policy("lean")(q, [h], 4096).input_prompt for v in q.options.values())

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.bind18 import Evidence
from telco.eighteen import Policy, baseline, frame, pair_claim, proposed
from telco.semantic17 import Decision, segments
from telco.seventeen import Policy as Previous


def test_claims() -> None:
    assert pair_claim("The items are AMF / SMF respectively for (1) a and (2) b.") == ("AMF", "SMF")
    assert pair_claim("The items in order are service class / timer range.") == (
        "service class",
        "timer range",
    )
    assert not pair_claim("X / Y / Z")
    assert proposed("actor", "It falls to the MME to activate the bearer.") == "MME"
    assert proposed("actor", "The UPF is required to send the ARP to AMF.") == "UPF"
    assert proposed("actor", "Either UPF or SMF.") == ""
    assert proposed("column", "The Type entry for abc is Integer.") == "Integer"
    assert proposed("citation", "TS 23.501 is referenced here.") == "TS 23.501"
    assert proposed("quantity", "The duration is 0.03 s.") == "0.03 s"


def test_pair_and_baseline() -> None:
    q = ChallengeQuestion(
        "qid",
        "The actors are SMF / AMF respectively for "
        "(1) release the current session on expiry and (2) forward the session request.",
        {},
    )
    hits = [
        SearchResult(
            "The AMF shall release the current session on expiry.\n"
            "The SMF shall forward the session request.",
            0,
            {},
            "doc",
        )
    ]
    d = Decision("entity", 0.2, (0.2,) * len(segments(hits)))
    assert baseline(q, hits, 4096) == Previous("stable").choose(q, hits, 4096, d)
    route, p = Policy("align").choose(q, hits, 4096)
    assert route == "pair"
    assert q.question in p.input_prompt and "AMF" in p.input_prompt and p.n_tokens <= 4096
    with pytest.raises(ValueError):
        Policy("x")
    with pytest.raises(ValueError):
        Policy("align").choose(q, [], 4096)
    with pytest.raises(ValueError):
        Policy("align").choose(q, hits, 2)


def test_unknown_and_negative() -> None:
    hits = [SearchResult("The AMF shall release the current session on expiry.", 0, {}, "doc")]
    for stem in (
        "What is the role of UE?",
        "The AMF must not release the current session on expiry.",
    ):
        q = ChallengeQuestion("q", stem, {})
        assert Policy("units")(q, hits, 4096) == baseline(q, hits, 4096)[1]
    assert not frame(Evidence("line", ("AMF", "SMF"), "actor"), "Unspecified", False, "pair")

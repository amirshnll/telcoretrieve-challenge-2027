import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion

from telco.polarity import emit
from telco.reserve19 import Balanced, plan, select, variants
from telco.shield19 import shared


def test_protect() -> None:
    a = "The UE shall transmit the transport layer response upon expiry of the timer."
    q = ChallengeQuestion(
        "xx",
        "Which entity shall transmit the transport layer response upon expiry of the timer?",
        {},
    )
    assert shared(a, q.question) > 8
    for m in variants:
        g = Balanced(m)
        s = emit(q, a, "TRUE or FALSE?", 4096)
        assert g.reduce(q, "fallback", s, 4096)[1] == s
        b = emit(
            q,
            "A lengthy unrelated clause about the physical interface. " * 10 + a,
            "TRUE or FALSE?",
            4096,
        )
        assert g.reduce(q, "fallback", b, 4096)[0] == "clip"
        with pytest.raises(ValueError):
            g.reduce(q, "fallback", b, 4)
        assert g.reduce(q, "pair", b, 4096)[1] == b
    with pytest.raises(ValueError):
        Balanced("invalid")


def test_selection() -> None:
    assert select({"a": (9900, 25), "b": (9999, 18), "c": (10000, 1)}) == "b"
    with pytest.raises(ValueError):
        select({"a": (10000, 0)})
    assert len(plan("history", "span")) == 9
    assert plan("repeat", "span")[0].old == "b19official"
    with pytest.raises(ValueError):
        plan("unknown", "span")

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens

from telco.polarity import emit
from telco.shield19 import Shield, limits, protect, shared


def test_overlap() -> None:
    assert (
        shared("Can the UE send the response?", "The UE send the response after timer expiry.") == 5
    )
    assert shared("x", "y") == 0
    assert shared("x x x", "x x") == 2


def test_protect() -> None:
    q = ChallengeQuestion("xx", "What is the timer?", {"A": "20 ms", "B": "50 ms"})
    direct = "The UE shall activate the timer after the receipt of a new message."
    a = ChallengeQuestion(
        "xx", "Who shall activate the timer after the receipt of a new message?", {}
    )
    for k in limits:
        pol = Shield(k)
        assert protect(pol, a, direct)
        assert not protect(pol, q, "Several other fields are present.")
        p = emit(
            q,
            "A description of the interface. " * 13 + "The timer must not exceed 20 ms.",
            "Letter only.",
            4096,
        )
        name, new = pol.reduce(q, "fallback", p, 4096)
        assert (
            name == "clip"
            and count_tokens(new.input_prompt) < p.n_tokens
            and "20 ms" in new.input_prompt.split(q.question)[0]
        )
        assert pol.reduce(q, "pair", p, 4096) == ("keep", p)
        with pytest.raises(ValueError):
            pol.reduce(q, "fallback", p, 1)
    with pytest.raises(ValueError):
        Shield("bad")

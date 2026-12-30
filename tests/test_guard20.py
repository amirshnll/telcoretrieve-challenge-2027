import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.claim20 import Pair
from telco.eighteen import Policy
from telco.guard20 import CHOICE, TRUTH, Guard, anchor, eligible, hint, task
from telco.transfer19 import remap
from telco.verify19 import context

S = "The UE shall send the request to the serving function."
Q = ChallengeQuestion("R", "What sends the request?", {"A": "gNB", "B": "AMF", "C": "UE"})
H = [SearchResult(S, 1.0, {}, "Rel-19/file")]


def test_unique_anchor() -> None:
    assert anchor(Q, S) == "UE"
    assert anchor(Q, S + " The AMF.") == ""
    assert anchor(Q, "UEX") == ""
    assert anchor(ChallengeQuestion("R", "Which is NOT required?", Q.options), S) == ""
    assert anchor(ChallengeQuestion("R", Q.question, remap(Q.options, 1)), S) == "UE"
    assert hint(Q, S, "base", "plain") == "base"
    assert "UE" in hint(Q, S, "base", "cue")


def test_truth() -> None:
    pair = Pair(S, "UE", "AMF")
    assert "differ" in task(pair, True).lower()
    assert "identical" in task(pair, False).lower()
    assert eligible("quantity", "safe") and not eligible("actor", "safe")
    assert eligible("column", "fields")
    assert not eligible("term", "fields")
    assert eligible("actor", "exact")
    with pytest.raises(ValueError):
        Guard("fake")
    for mode in TRUTH:
        for mc in CHOICE:
            p = Guard(mode + "-" + mc)(Q, H, 4096)
            assert all(v in p.input_prompt for v in Q.options.values())
            assert context(Q, p.input_prompt)
    query = ChallengeQuestion("r", "The UE shall send the request to the serving function.", {})
    assert Guard("safe-plain")(query, H, 4096) == Policy("align")(query, H, 4096)

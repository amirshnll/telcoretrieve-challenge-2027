import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.claim20 import Pair, assertion, identify, match, split_claim


def test_negation() -> None:
    for s in (
        "It is not true that X",
        "It is incorrect to say that X",
        "It is not the case that X",
        "It is false that X",
    ):
        assert split_claim(s) == ("X", True)
    assert split_claim("No node shall retransmit.") == ("No node shall retransmit.", False)
    assert split_claim("X is not required.") == ("X is not required.", False)
    assert identify("actor", "It falls to the AMF to send the request.") == "AMF"
    assert identify("term", "The term data element means transport content.") == "data element"
    assert identify("column", 'In the table, row "X" has M in column "Y".') == "M"
    assert identify("column", "The value is 10 and 11.") == ""
    assert identify("term", "No binding.") == ""


def test_subject() -> None:
    s = "The UE shall send the request to the serving function."
    hits = [SearchResult(s, 1.0, {}, "doc")]
    claim = "The AMF is required to send the request to the serving function."
    q = ChallengeQuestion("ID", claim, {})
    pair = match(q, claim, hits)
    assert pair and pair.expected == "UE" and pair.claimed == "AMF"
    assert match(q, "The AMF shall not send the request to the serving function.", hits) is None
    assert match(q, claim, hits + [SearchResult(s.replace("UE", "SMF"), 1.0, {}, "d")]) is None
    with pytest.raises(ValueError):
        Pair("", "a", "b")
    assert "Different" in pair.task(True)
    assert "Same" in pair.task(False)
    assert assertion(claim, False, "contrast") == "TRUE or FALSE?"
    assert "invert" in assertion(claim, True, "contrast")
    assert "not" in assertion("The UE shall not transmit.", False, "scope").lower()

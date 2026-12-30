import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Q

from telco.run21 import alternate, sources


def test_inputs() -> None:
    assert sources("official") == ("../data/Test.csv", "a18public", "c20official")
    assert sources("confirmation")[1:] == ("p20final18a", "p20final20c")
    assert sources("transfer")[2] == "p21transfer20c"
    with pytest.raises(ValueError):
        sources("other")


def test_reverse() -> None:
    q = Q("i", "Which?", {"A": "red", "B": "green", "C": "blue"})
    rev = alternate(q)
    assert rev.options == {"A": "blue", "B": "green", "C": "red"}
    assert alternate(rev) == q
    linked = Q("j", "Which?", {"A": "x", "B": "y", "C": "All of the above"})
    assert alternate(linked) == linked


def test_match_panel() -> None:
    from telco.run21 import match_panel

    q = Q("primary-001", "Which?", {"A": "red", "B": "green", "C": "blue"})
    r = Q("stress-001", "Which?", {"A": "green", "B": "blue", "C": "red"})
    assert match_panel([q], [r]) == [Q(q.id, r.question, r.options)]
    for bad in (Q("stress-002", r.question, r.options), Q(r.id, "Other?", r.options)):
        with pytest.raises(ValueError):
            match_panel([q], [bad])

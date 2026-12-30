import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.policy23 import Policy, replacement

CLAIM = "When access is valid, the UE must transmit the current identifier."
SOURCE = CLAIM.replace("UE must", "AMF shall")


def test_conditional_pair_and_negative_guard() -> None:
    q = Question("x", CLAIM, {})
    change = replacement(q, (SOURCE,), "basic", "align")
    assert change and change.route == "actor"
    assert "AMF" in change.task and "UE" in change.task
    negated = Question("x", "It is not true that " + CLAIM, {})
    assert replacement(negated, (SOURCE,), "basic", "align") is None
    with pytest.raises(ValueError):
        Policy("unregistered")


def test_quantity_and_fallback() -> None:
    q = Question("x", "The maximum transit time is 50 ms.", {})
    evidence = ("The maximum transit time is 0.1 s.",)
    result = replacement(q, evidence, "earlier", "units")
    assert result and result.route == "quantity"
    assert "100 ms" in result.task
    assert replacement(q, evidence, "earlier", "align") is None
    assert replacement(q, ("a stray 50 ms",), "earlier", "units") is None


def test_recover_complete_unit_independently_of_order() -> None:
    text = "What is the maximum input current for the receiver during startup?"
    evidence = ("During startup the maximum input current for the receiver is 40 mA.",)
    q = Question("x", text, {"A": "20 mA", "B": "40 mA", "C": "50 mA"})
    r = Question("x", text, {"A": "50 mA", "B": "20 mA", "C": "40 mA"})
    left = replacement(q, evidence, "partial", "units")
    assert left and left.route == "restored"
    assert left == replacement(r, evidence, "partial", "units")

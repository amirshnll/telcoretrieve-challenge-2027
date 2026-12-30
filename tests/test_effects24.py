from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.effects24 import difference, record
from telco.reconcile import Snapshot


def test_isolate_response_cue() -> None:
    q = Question("a", "Which?", {"A": "one", "B": "two"})
    a = Snapshot("a", ["d"], ["s"], "s\n\nWhich?\nA. one\nB. two\nLetter", "A")
    b = replace(a, prompt=a.prompt + " only.", answer="B")
    assert difference(q, a, b) == "cue"
    assert difference(q, b, b) == "same"
    assert difference(q, a, replace(b, prompt="more " + b.prompt)) == "body"
    with pytest.raises(ValueError):
        difference(q, a, replace(b, key="x"))


def test_count_actual_flips_without_credit_for_wrong_changes() -> None:
    assert record("A", "B", "C") == "both_wrong"
    assert record("A", "B", "B") == "gained"
    assert record("A", "B", "A") == "lost"
    assert record("A", "A", "A") == "retained"

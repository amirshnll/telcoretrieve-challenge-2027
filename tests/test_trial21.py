import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Q

from telco.mapping21 import Layout
from telco.trial21 import Trial, choose, validate


def test_select() -> None:
    a = Trial("alpha", 99, 90, 9999)
    b = Trial("short", 95, 95, 9990)
    c = Trial("front", 99, 99, 10000)
    assert choose([a, b, c]) == b
    for group in ([], [c], [a, a], [Trial("last", 101, 80, 9800)]):
        with pytest.raises(ValueError):
            choose(group)


def test_validate() -> None:
    q = Q("i", "test", {"A": "Z", "B": "X"})
    layout = Layout.make(q, "alpha", "")
    validate(layout, "A", "B", {"A": "B", "B": "A"})
    for result, back in [("A", layout.back), ("B", {"A": "A", "B": "B"})]:
        with pytest.raises(ValueError):
            validate(layout, "A", result, back)

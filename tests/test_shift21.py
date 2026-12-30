import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Q

from telco.shift21 import distance, normalize


def test_distance() -> None:
    assert distance(["a", "a", "b"], ["b", "b", "a"]) == pytest.approx(1 / 3)
    assert distance(["a", "a"], ["a"]) == 0
    assert distance(["a"], ["b"]) == 1
    with pytest.raises(ValueError):
        distance([], ["a"])


def test_normalization() -> None:
    q = Q("q", "Is “foo” allowed?", {"A": "yes", "B": "no"})
    other = normalize(q)
    assert other.question == 'Is "foo" allowed?'
    assert other.options == q.options and other.id == q.id
    assert normalize(other) == other

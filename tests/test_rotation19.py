import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion

from telco.reconcile import Snapshot
from telco.rotation19 import agreement, permutation, transform


def test_transform() -> None:
    q = ChallengeQuestion("xx", "Which?", {"A": "First", "B": "Second", "C": "Third"})
    y = transform(q, 1)
    assert y.question == q.question and y.id == q.id
    assert y.options["A"] == "Second" and y.options["C"] == "First"
    assert permutation([q], [y]) == 1
    with pytest.raises(ValueError):
        permutation([q], [q])
    with pytest.raises(ValueError):
        transform(ChallengeQuestion("b", "Claim", {}), 1)
    x = Snapshot("xx", ["d"], ["abc"], "Q", "A")
    z = Snapshot("xx", ["d"], ["abc"], "changed", "C")
    assert agreement([q], [y], [x], [z]) == 1
    with pytest.raises(ValueError):
        agreement([q], [y], [x], [])

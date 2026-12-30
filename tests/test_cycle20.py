import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion

from telco.cycle20 import accuracy, locations
from telco.reconcile import Snapshot
from telco.rotation19 import transform

Q = ChallengeQuestion("R", "Entity?", {"A": "UE", "B": "AMF", "C": "gNB"})
A = Snapshot("R", ["d"], ["t"], "body", "A")


def test_correctness() -> None:
    b = Snapshot("R", ["d"], ["t"], "body", "C")
    x = ([Q], [A])
    y = ([transform(Q, 1)], [b])
    z = ([transform(Q, 2)], [A])
    stats = accuracy([x, y, z], {"R": "A"})
    assert stats["correct"] == 2 and stats["attempts"] == 3 and stats["always"] == 0
    letters = stats["by_letter"]
    assert isinstance(letters, dict)
    assert letters["B"] == {"correct": 0, "n": 1}
    with pytest.raises(ValueError):
        accuracy([x, y], {"R": "A"})
    with pytest.raises(ValueError):
        accuracy([x, y, y], {"R": "A"})
    assert locations("18a") == ("p20primary18a", "p20stress18a")
    assert locations("20c") == ("c20primary", "c20stress")
    with pytest.raises(ValueError):
        locations("fake")

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion

from telco.order20 import stability, variations
from telco.reconcile import Snapshot
from telco.rotation19 import transform

Q = ChallengeQuestion("R", "Node?", {"A": "UE", "B": "AMF", "C": "gNB"})
P = ChallengeQuestion("S", "Timer?", {"A": "1", "B": "2", "C": "3", "D": "4", "E": "5"})
A = Snapshot("R", ["d"], ["t"], "body", "A")


def test_coverage() -> None:
    cases = variations([Q, P], [transform(Q, 2), transform(P, 1)])
    assert [len(g) for g in cases] == [2, 2, 1, 1]
    assert len({g[-1].options["A"] for g in cases}) == 4
    with pytest.raises(ValueError):
        variations([Q], [Q])
    with pytest.raises(ValueError):
        variations([Q], [P])


def test_response() -> None:
    b = Snapshot("R", ["d"], ["t"], "new", "C")
    z = Snapshot("R", ["d"], ["t"], "new", "A")
    panels = [([transform(Q, 1)], [b]), ([transform(Q, 2)], [z])]
    stats = stability([Q], [A], panels)
    assert stats["same"] == 1 and stats["pairs"] == 2 and stats["all"] == 0
    assert stats["first"] == 1 and stats["letter"] == 1
    with pytest.raises(ValueError):
        stability([Q], [A], panels[:1])
    with pytest.raises(ValueError):
        stability([Q], [A], [panels[0], panels[0]])
    with pytest.raises(ValueError):
        stability([Q], [A], [([transform(Q, 1)], [Snapshot("R", [], [], "x", "C")]), panels[1]])


def test_third_rotation() -> None:
    from telco.order20 import NAMES

    assert NAMES.get("20c") == "c20official"

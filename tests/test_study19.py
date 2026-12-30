from dataclasses import replace

import pytest

from telco.reconcile import Snapshot
from telco.study19 import adjust_pair, paired, release, summary
from telco.synthesis import Fact
from telco.validation import Result


def test_rotated() -> None:
    x = Result("1", "23", "actor", "mc", "A", "A", 85, 1, 1, True, "correct")
    y = replace(x, truth="B", answer="B")
    assert paired([x], [y])["both"] == 1
    assert paired([x], [replace(y, answer="A")])["lost"] == 1
    with pytest.raises(ValueError):
        paired([x], [x])
    with pytest.raises(ValueError):
        paired([x], [replace(y, topic="other")])
    assert summary([x])["mean_tokens"] == 85
    with pytest.raises(ValueError):
        summary([])


def test_gate() -> None:
    assert release(9999, [0, 1, 1, 2], 0, 1, True)
    assert not release(10000, [0, 0, 0, 0], 0, 0, True)
    assert not release(9990, [1, 1, 1, -1], 1, 1, True)
    assert not release(9990, [1, 1, 1, 1], 1, -1, True)
    with pytest.raises(ValueError):
        release(0, [], 1, 1, True)


def test_adjust() -> None:
    x = Result("1", "23", "actor", "mc", "A", "B", 85, 1, 1, True, "generator")
    snap = Snapshot("1", ["d", "e"], ["UE shall act.", "UE may wait."], "UE shall act.\n\nQ", "B")
    f = Fact("d", "23.001", "actor", "act", "UE", "UE shall act.")
    g = replace(f, doc="e", evidence="UE may wait.")
    assert adjust_pair(x, snap, [f, g], "Q").outcome == "compression"
    with pytest.raises(ValueError):
        adjust_pair(x, snap, [f], "Q")

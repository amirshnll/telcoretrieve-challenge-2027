import pytest

from telco.controls17 import alignment, controls
from telco.reconcile import Snapshot
from telco.runner17 import plans


def test_controls() -> None:
    group = controls("history")
    assert len(group) == 9
    for a, b in zip(group, plans("history", "focused"), strict=True):
        assert a.mode == "stable" and a.bank == b.bank
        assert a.old == b.name and a.name != b.name
    assert controls("paired")[0].old == "p17alt17"
    assert controls("early") + controls("recent") == group
    with pytest.raises(ValueError):
        controls("official")


def test_alignment() -> None:
    x = Snapshot("1", ["k"], ["a"], "p", "A")
    y = Snapshot("1", ["k"], ["a"], "z", "B")
    assert alignment([x], [y], ["semantic_quantity"], ["fallback"]) == (1, 1)
    assert alignment([x], [x], ["joint"], ["joint"]) == (0, 0)
    with pytest.raises(ValueError):
        alignment([x], [y], ["joint"], ["joint"])
    with pytest.raises(ValueError):
        alignment([x], [y], ["semantic_entity"], ["joint"])
    with pytest.raises(ValueError):
        alignment([x], [Snapshot("1", ["k"], ["a"], "p", "B")], ["joint"], ["joint"])

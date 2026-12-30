import pytest

from telco.bank24 import paired, paths
from telco.synthesis import Fact, Item


def test_disjoint_control_folders() -> None:
    a, b = paths("original")
    assert a.name == b.old and a.bank == b.bank
    assert paths("rewrite")[0].name != a.name
    with pytest.raises(ValueError):
        paths("official")


def test_rewrite_keeps_labels_and_fact() -> None:
    f = Fact("a", "23.501", "rule", "x", "UE", "y")
    item = Item(f, "The UE shall respond. (according to 3GPP Rel-19, TS 23.501)", {}, "TRUE")
    other = paired([item], set())[0]
    assert other.fact == item.fact and other.answer == item.answer
    assert item.question != other.question
    with pytest.raises(ValueError):
        paired([item, item], set())

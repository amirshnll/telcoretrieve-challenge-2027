from dataclasses import replace

import pytest

from telco.contrast12 import assert_prefix, groups, holm, merge, stats
from telco.reconcile import Snapshot
from telco.validation import Result

x = Result("1", "23", "actor", "tf", "FALSE", "TRUE", 50, 1, 1, True, "generator")
y = replace(x, key="2", truth="TRUE", outcome="correct")


def test_adjustment() -> None:
    assert holm([0.02, 0.04, 0.01]) == pytest.approx([0.04, 0.04, 0.03])
    assert holm([1, 1, 1]) == [1, 1, 1]
    with pytest.raises(ValueError):
        holm([-0.1, 0.01, 0.5])
    with pytest.raises(ValueError):
        holm([0.2])


def test_group_counts_and_duplicates() -> None:
    data = {s: [x, y] for s in ("9", "10", "11", "12")}
    assert stats(data)["9"]["fp"] == 1
    assert groups(data, ["a", "b"])["b"]["10"]["correct"] == 1
    assert len({r.key for r in merge(data, data)["9"]}) == 4
    with pytest.raises(ValueError):
        groups(data, ["a"])
    with pytest.raises(ValueError):
        stats({**data, "10": [y, x]})


def test_prefix() -> None:
    a = Snapshot("x", ["a"], ["a text"], "prompt", "TRUE")
    b = replace(a, ids=["a", "b"], texts=["a text", "b text"])
    assert_prefix(a, b)
    with pytest.raises(ValueError):
        assert_prefix(b, a)
    with pytest.raises(ValueError):
        assert_prefix(a, replace(a, texts=["drift"]))

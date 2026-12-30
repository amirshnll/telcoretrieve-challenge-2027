from dataclasses import replace

import pytest

from telco.report22 import Gate, common, pair_counts


def test_gate() -> None:
    g = Gate(9999, 155, 50, True, 0, (0, 1, 1, 0, 0), 1)
    assert g.passed()
    for change in (
        replace(g, cost=10000),
        replace(g, rotated=154),
        replace(g, reverse=49),
        replace(g, repeat=False),
        replace(g, drift=1),
        replace(g, old=(-1, 1, 1, 0, 1)),
        replace(g, new=0),
    ):
        assert not change.passed()


def test_common_errors() -> None:
    assert common([[False, True], [False, False], [False, True]], [True, False]) == {
        "shared": 1,
        "fixed": 1,
        "remaining": 0,
    }
    with pytest.raises(ValueError):
        common([[True], [True, True], [True]], [True])


def test_pairing() -> None:
    assert pair_counts([("a", True), ("b", False), ("b", True), ("a", True)]) == 1
    with pytest.raises(ValueError):
        pair_counts([("a", True)])

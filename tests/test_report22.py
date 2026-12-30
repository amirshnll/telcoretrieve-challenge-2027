import json
from dataclasses import replace
from pathlib import Path

import pytest

from telco.report22 import Gate, common, pair_counts, verify_cost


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


def test_final_cost_uses_the_last_selection(tmp_path: Path) -> None:
    intermediate = {"mode": "roles", "trials": [{"mode": "roles", "cost": 9000}]}
    final = {"mode": "hybrid", "trials": [{"mode": "hybrid", "cost": 9900}]}
    (tmp_path / "p22frozen.json").write_text(json.dumps(intermediate))
    (tmp_path / "p22selected.json").write_text(json.dumps(final))
    verify_cost(tmp_path, "hybrid", 9900)
    with pytest.raises(ValueError):
        verify_cost(tmp_path, "roles", 9000)
    with pytest.raises(ValueError):
        verify_cost(tmp_path, "hybrid", 9901)

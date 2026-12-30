from pathlib import Path

import pytest

from telco.candidate18 import batch_plan, check_inputs, summarize_history
from telco.runner18 import plans


def test_candidate_paths() -> None:
    root = Path("runs")
    a, b = batch_plan(root, "live")
    assert a == root / "p18confirm"
    assert b == plans("live", "align")
    a, b = batch_plan(root, "history")
    assert a == root
    assert [r.name[3:] for r in b] == [r.name[3:] for r in plans("history", "units")]
    assert all(r.mode == "align" and r.name.startswith("a18") for r in b)
    a, b = batch_plan(root, "official")
    assert a == root and len(b) == 1
    assert b[0].name == "a18public" and b[0].mode == "align" and not b[0].old
    with pytest.raises(ValueError):
        batch_plan(root, "other")


def test_input_limits() -> None:
    check_inputs(100, False, 100)
    for args in [(99, False, 99), (100, True, 100), (100, False, 101)]:
        with pytest.raises(ValueError):
            check_inputs(*args)


def test_historical_totals() -> None:
    totals = {"16": 1633, "17s": 1634, "18": 1634}
    assert summarize_history(totals, 1820) == {"16": 1, "17s": 0}
    assert summarize_history({**totals, "18": 1632}, 1820)["17s"] == -2
    for invalid in ({"16": 1}, {**totals, "18": 1821}, {**totals, "18": -1}):
        with pytest.raises(ValueError):
            summarize_history(invalid, 1820)
    with pytest.raises(ValueError):
        summarize_history(totals, 1819)

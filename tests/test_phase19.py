import json
from dataclasses import replace
from pathlib import Path

import pytest

from telco.phase19 import DatasetReport, check_history, savings, subset, transition
from telco.study19 import LABELS
from telco.validation import Result


def test_subset() -> None:
    x = Result("1", "23", "actor", "mc", "A", "A", 85, 1, 1, True, "correct")
    y = replace(x, key="2", family="24")
    data = {p: [x, y] for p in LABELS}
    data["19"] = [x, replace(y, answer="B", outcome="generator", tokens=71)]
    assert subset(data)["19"][0].key == "2"
    assert transition(data)["lost"] == 1
    assert transition(data)["reduced"] == 1
    with pytest.raises(ValueError):
        subset({**data, "19": [x]})
    with pytest.raises(ValueError):
        check_history(data)


def test_cost() -> None:
    assert savings(12271, 9685)["saved"] == 2586
    assert savings(12271, 9685)["break_even_pp"] > 0
    with pytest.raises(ValueError):
        savings(0, 81)


def test_stale(tmp_path: Path) -> None:
    report = DatasetReport(tmp_path)
    (tmp_path / "main.json").write_text(
        json.dumps({"rows": {p: [] for p in LABELS}, "summary": {}})
    )
    with pytest.raises(ValueError):
        report.panel("main")


def test_invalid_group() -> None:
    from telco.phase19 import baseline_group

    assert baseline_group({"summary": {"17s": 1}}, "17s") == 1
    with pytest.raises(ValueError):
        baseline_group({}, "17s")

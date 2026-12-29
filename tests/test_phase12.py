from dataclasses import replace
from pathlib import Path

import pytest

from telco.contrast12 import PHASES
from telco.phase12 import compare_all, csv_rows, evaluate_gate, load_panel, subset
from telco.validation import Result

x = Result("1", "23", "actor", "tf", "FALSE", "TRUE", 50, 1, 1, True, "generator")
y = replace(x, key="2", truth="TRUE", outcome="correct")
data = {s: [x, y] for s in PHASES}


def test_primary_pairs() -> None:
    assert subset(data, [True, False])["9"] == [x]
    with pytest.raises(ValueError):
        subset(data, [True])
    better = {**data, "12": [replace(x, answer="FALSE", outcome="correct"), y]}
    summary = compare_all(better)
    assert summary["11"]["gained"] == 1
    assert summary["9"]["holm"] == 1
    gate = evaluate_gate(better, better, [data] * 4)
    assert gate["passed"]
    assert not evaluate_gate(data, better, [{**data, "9": better["12"]}] * 4)["passed"]


def test_export(tmp_path: Path) -> None:
    path = tmp_path / "cases.csv"
    csv_rows(path, {"primary": data}, {"primary": (["a", "b"], [0.75, 0.9])})
    assert len(path.read_text().splitlines()) == 3
    with pytest.raises(FileNotFoundError):
        load_panel(tmp_path, "absent")

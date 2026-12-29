from dataclasses import replace
from pathlib import Path

import pytest

from telco.contrast13 import PHASES
from telco.phase13 import decision, dual_counts, write_rows
from telco.validation import Result

x = Result("1", "23", "actor", "tf", "FALSE", "TRUE", 50, 1, 1, True, "generator")
y = replace(x, key="2", truth="TRUE", outcome="correct")
data = {p: [x, y] for p in PHASES}


def test_release_guard() -> None:
    better = {**data, "13": [replace(x, answer="FALSE", outcome="correct"), y]}
    assert decision(better, [data] * 4)["pass"]
    assert not decision(data, [{**data, "9": better["13"]}] * 4)["pass"]
    assert not decision({**data, "12": better["13"]}, [data] * 4)["pass"]
    with pytest.raises(ValueError):
        decision(data, [])


def test_dual_and_export(tmp_path: Path) -> None:
    assert dual_counts(data, [True, False])["13"]["retained"] == 1
    with pytest.raises(ValueError):
        dual_counts(data, [True])
    dest = tmp_path / "raw.csv"
    write_rows(dest, {"primary": data}, {"primary": (["a", "b"], [0.6, 0.8], [0.59, 0.7])})
    assert len(dest.read_text().splitlines()) == 3

from dataclasses import replace

import pytest

from telco.contrast13 import PHASES, adjust, calibration, combine, compare_five, subset, summarize
from telco.reliability import Record
from telco.validation import Result

x = Result("1", "23", "actor", "tf", "FALSE", "TRUE", 50, 1, 1, True, "generator")
y = replace(x, key="2", truth="TRUE", outcome="correct")
data = {p: [x, y] for p in PHASES}


def test_controls() -> None:
    assert summarize(data)["9"]["fp"] == 1
    assert len({x.key for x in combine(data, data)["13"]}) == 4
    with pytest.raises(ValueError):
        summarize({**data, "13": [y, x]})
    with pytest.raises(ValueError):
        subset(data, [True])
    assert subset(data, [False, True])["13"] == [y]
    changed = {**data, "13": [replace(x, answer="FALSE", outcome="correct"), y]}
    tests = compare_five(changed)
    assert tests["11"]["gained"] == 1
    assert tests["12"]["holm"] == 1


def test_familywise() -> None:
    assert adjust([0.02, 0.04, 0.01, 0.5]) == pytest.approx([0.06, 0.08, 0.04, 0.5])
    assert adjust([0.7, 0.5, 0.5, 0.6]) == [1, 1, 1, 1]
    with pytest.raises(ValueError):
        adjust([0.03])
    with pytest.raises(ValueError):
        adjust([0, 2, 0.02, 0.1])


def test_calibrated_diagnostics() -> None:
    a = Record("h", "TRUE", 0.95, 0.90)
    b = replace(a, digest="b")
    result = calibration([a, b], [x, y], 0.0)
    assert result["raw"]["high_confidence_errors"] == 1
    assert result["scaled"]["high_confidence_errors"] == 0
    with pytest.raises(ValueError):
        calibration([a], [replace(x, answer="FALSE")], 0.9)

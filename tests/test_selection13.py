from dataclasses import replace

import pytest

from telco.reliability import Record
from telco.selection13 import Score, adjusted, decide, fit, gate
from telco.validation import Result

x = Result("1", "23", "actor", "tf", "FALSE", "TRUE", 50, 1, 1, True, "generator")
y = replace(x, key="2", truth="TRUE", outcome="correct")


def test_calibration() -> None:
    a = Record("h", "TRUE", 0.95, 0.9)
    b = replace(a, digest="g")
    assert fit([a, b], [x, y]) == pytest.approx(0, abs=1e-8)
    assert fit([a], [y]) == 1
    assert adjusted([a], [x], 0)[0].probability == 0.5
    assert adjusted([a], [replace(y, kind="mc")], 0)[0].probability == 0.25
    with pytest.raises(ValueError):
        fit([], [])
    with pytest.raises(ValueError):
        adjusted([a], [x], -1)


def test_selection() -> None:
    base = Score(70, 87.0, 4, 5, 9500)
    better = Score(71, 88.0, 4, 4, 9600)
    unsafe = Score(72, 89.0, 6, 3, 9450)
    assert decide({"base": base, "focus": better, "source": unsafe}) == "focus"
    assert decide({"base": base, "focus": unsafe}) == "base"
    assert gate(better, [base] * 4, [0.0, 1.0, 0.0, 0.0])
    assert not gate(base, [better] * 4, [0.0, 0.0, 0.0, 0.0])
    assert not gate(better, [base] * 4, [-1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        gate(better, [], [])

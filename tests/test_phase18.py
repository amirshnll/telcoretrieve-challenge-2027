from dataclasses import replace
from math import nan

import pytest

from telco.phase18 import absolute, combine, gate, transitions
from telco.validation import Result
from telco.verify18 import PHASES


def sample(key: str) -> Result:
    return Result(key, key, "actor", "mc", "A", "A", 100, 1, 1, True, "correct")


def test_gate() -> None:
    inputs = ([0.1, 0.2], [0, 2, 0, 1], [1, 1], [1, 0], [True, True])
    assert gate(181, *inputs) == "candidate"
    assert gate(180, *inputs) == "retain"
    assert gate(186, [-1.0, 2.0], *inputs[1:]) == "retain"
    assert gate(188, inputs[0], [1, 1, 0, -1], *inputs[2:]) == "retain"
    assert gate(188, *inputs[:2], [-1, 0], *inputs[3:]) == "retain"
    assert gate(188, *inputs[:3], [1, -1], inputs[4]) == "retain"
    assert gate(188, *inputs[:4], [True, False]) == "retain"
    with pytest.raises(ValueError):
        gate(201, *inputs)
    with pytest.raises(ValueError):
        gate(184, [nan, 1.0], *inputs[1:])
    with pytest.raises(ValueError):
        gate(184, [0.1], *inputs[1:])


def test_pooled() -> None:
    row = sample("x")
    panel = {p: [row] for p in PHASES}
    merged = combine({"a": panel, "b": panel})
    assert len({x.key for x in merged["18"]}) == 2
    with pytest.raises(ValueError):
        combine({})
    with pytest.raises(ValueError):
        combine({"x": {"18": [row]}})
    assert absolute([row]) == (100.0, 100.0)
    with pytest.raises(ValueError):
        absolute([])
    assert absolute([row, replace(row, key="a", answer="B")]) == (50.0, 50.0)


def test_transitions() -> None:
    a = sample("x")
    b = replace(a, answer="B", outcome="generator")
    assert transitions([a], [b]) == {"introduced_generator": 1}
    assert transitions([b], [a]) == {"fixed_generator": 1}
    with pytest.raises(ValueError):
        transitions([a], [replace(b, key="y")])

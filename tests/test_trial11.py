from dataclasses import replace

import pytest

from telco.trial11 import accepted, choose, errors, fidelity, persistence
from telco.validation import Result


def case(i: int = 0) -> Result:
    return Result(str(i), str(i), "actor", "tf", "TRUE", "TRUE", 100, 1, 1, True, "correct")


def test_decision_is_conservative() -> None:
    assert choose((70, 88.5), (70, 88.4), (71, 84), (71, 85)) == "focus"
    assert choose((70, 88), (72, 89), (70, 87), (72, 88)) == "full"
    assert choose((70, 88), (68, 90), (70, 85), (71, 84)) == "focus"
    assert accepted([(80.0, 84.0), (82.0, 86.0)], (82.0, 86.0), [0, 1], True)
    assert not accepted([(80.0, 84.0), (82.0, 86.0)], (83.0, 85.0), [0, 1], True)
    assert not accepted([(80.0, 84.0), (82.0, 86.0)], (83.0, 87.0), [-1, 2], True)
    with pytest.raises(ValueError):
        accepted([], (90.0, 90.0), [], True)


def test_persistent_misses_require_support_and_identical_tasks() -> None:
    x = replace(case(), answer="FALSE", outcome="generator")
    y = replace(case(1), truth="FALSE", outcome="generator")
    assert errors([x, y]) == {"tp": 0, "tn": 0, "fp": 1, "fn": 1}
    assert persistence([[x, y], [case(), y]])["persistent_generator"] == 1
    assert persistence([[x], [replace(x, retained=False)]])["persistent_generator"] == 0
    with pytest.raises(ValueError):
        persistence([[x], [y]])


def test_order_requires_identical_lines() -> None:
    assert fidelity("one\ntwo", "two\none")
    assert not fidelity("one\ntwo", "two\nother")
    assert not fidelity("one\none", "one")

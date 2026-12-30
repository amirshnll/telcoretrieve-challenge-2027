from dataclasses import replace

import pytest

from telco.compare23 import changes, gate, paired
from telco.validation import Result


def test_rewording_with_different_answers() -> None:
    a = Result("1", "f", "rule", "tf", "TRUE", "TRUE", 1, 0, 0, False, "correct")
    b = replace(a, answer="FALSE")
    assert paired([a], [b]) == {
        "n": 1,
        "both": 0,
        "same": 0,
        "original": 1,
        "rewrite": 0,
        "lost": 1,
        "gained": 0,
    }
    with pytest.raises(ValueError):
        paired([a], [replace(b, truth="FALSE")])
    with pytest.raises(ValueError):
        paired([a], [replace(a, key="2")])


def test_paired_significance_and_length() -> None:
    result = changes([False] * 6, [True] * 6)
    assert result["gained"] == 6 and result["p"] == 0.03125
    with pytest.raises(ValueError):
        changes([True], [])


def test_strict_gate() -> None:
    assert gate(True, [0] * 7, 0, 1, 1, 0)
    assert not gate(True, [0] * 7, 0, 1, 0, 0)
    assert not gate(True, [0] * 6 + [-1], 0, 1, 3, 0)
    assert not gate(True, [0] * 7, -1, 1, 3, 0)
    assert not gate(False, [0] * 7, 0, 1, 3, 0)

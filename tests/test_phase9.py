from dataclasses import replace
from pathlib import Path

import pytest

from telco.phase9 import figure, promote, subset, verify_keys
from telco.validation import Result, compare


def item(key: str = "01") -> Result:
    return Result(key, "22.000", "field", "mc", "B", "B", 125, 1, 1, True, "correct")


def test_promotion_requires_duration_independent_accuracy_and_score() -> None:
    a = item()
    good = compare([a], [replace(a, tokens=91)])
    expensive = compare([a], [replace(a, tokens=126)])
    broken = compare([a], [replace(a, tokens=90, answer="C")])
    assert promote([good] * 3, good, 12999, 100)
    assert not promote([good, good, expensive], good, 12600, 100)
    assert not promote([good] * 3, broken, 12600, 100)
    assert not promote([good] * 3, good, 13000, 100)
    with pytest.raises(ValueError):
        promote([], good, 800, 0)


def test_paired_subset_must_match_keys() -> None:
    a, b = item(), item("02")
    assert subset([a, b], [a, b], {"02"}) == compare([b], [b])
    with pytest.raises(ValueError):
        subset([a, b], [b, a], {"02"})
    with pytest.raises(ValueError):
        subset([a, b], [a, b], {"bogus"})
    with pytest.raises(ValueError):
        verify_keys({"a", "b"}, {"c"})


def test_chart_output(tmp_path: Path) -> None:
    p = compare([item()], [item()])
    path = tmp_path / "plot.png"
    figure({"Control": p}, path)
    assert path.read_bytes().startswith(b"\x89PNG")

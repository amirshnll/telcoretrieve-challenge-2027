from random import Random

import pytest

from telco.bank22 import build_item, tasks, validate
from telco.synthesis import Fact


def test_plan() -> None:
    for size in (1, 2):
        sample = tasks(size, Random(22))
        assert len(sample) == 100 * size
        assert sum(n == 5 for n, _ in sample) == 15 * size
        assert sum(k == "FALSE" for _, k in sample) == 25 * size


def test_binding() -> None:
    f = Fact("d", "23.333", "number", "The timer is @.", "20 ms", "The timer is 20 ms.")
    row = build_item(f, 4, "C", (), 2, Random(4))
    assert row.answer == "C" and row.options["C"] == "20 ms"
    validate(row)
    row.options["C"] = "500 ms"
    with pytest.raises(ValueError):
        validate(row)


def test_pair() -> None:
    f = Fact("d", "23.333", "pair", '"First" and "Other" in "Time"', "3 ms / 4 ms", "x")
    row = build_item(f, 0, "FALSE", ("7 ms / 8 ms",), 1, Random(1))
    assert "4 ms / 3 ms" in row.question
    assert "3 ms / 4 ms" not in row.question
    validate(row)

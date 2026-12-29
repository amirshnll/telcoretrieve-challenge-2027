from dataclasses import replace

import pytest

from telco.phase11 import grouped, guard, holm, join
from telco.validation import Result


def test_two_control_correction() -> None:
    assert holm(0.01, 0.08) == (0.02, 0.08)
    assert holm(0.4, 0.3) == (0.6, 0.6)
    assert holm(1.0, 0.75) == (1.0, 1.0)
    with pytest.raises(ValueError):
        holm(0.2, -0.01)


def test_pooled_ids_and_subgroup_integrity() -> None:
    x = Result("01", "23.123", "actor", "tf", "TRUE", "TRUE", 85, 1, 1, True, "correct")
    t = ([x], [x], [x])
    combined = join(t, t)
    assert len({r.key for r in combined[0]}) == 2
    assert guard(t) == 0
    assert guard(([x], [x], [replace(x, answer="FALSE", outcome="generator")])) == -100
    assert grouped(combined, ["double", "single"])["double"]["9"].new.correct == 1
    with pytest.raises(ValueError):
        grouped(combined, ["force"])

from dataclasses import replace

import pytest

from telco.trial23 import Score, choose, pair_counts


def test_reject_incomplete_and_over_budget() -> None:
    a = Score("align", 90, 81, 80, 9999)
    b = Score("units", 92, 82, 81, 10000)
    c = Score("direct", 91, 82, 79, 9800)
    assert choose([a, b, c]) == a
    assert choose([a, replace(b, total=9998), c]).mode == "units"
    with pytest.raises(ValueError):
        choose([a, a, b])
    with pytest.raises(ValueError):
        choose([a, b, replace(c, both=88)])


def test_paired_accuracy() -> None:
    assert pair_counts([True, False, True], [False, True, True]) == (2, 2, 1)
    with pytest.raises(ValueError):
        pair_counts([True], [False, False])

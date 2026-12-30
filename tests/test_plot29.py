import pytest

from telco.plot29 import history, rates, scale


def test_true_and_false_denominators_are_separate() -> None:
    assert rates({"tp": 30, "fn": 10, "tn": 54, "fp": 6}) == (75.0, 90.0)
    with pytest.raises(ValueError):
        rates({"tp": 30, "fn": 10, "tn": 54, "fp": 4})


def test_color_direction_and_ties_are_explicit() -> None:
    assert scale(12, [10, 12, 16], False) == pytest.approx(1 / 3)
    assert scale(12, [10, 12, 16], True) == pytest.approx(2 / 3)
    assert scale(1, [1, 1], True) == 0.5
    with pytest.raises(ValueError):
        scale(2, [1], False)


def test_require_five_banks_for_history() -> None:
    assert history([170, 174, 176, 178, 180]) == [85, 87, 88, 89, 90, 87.8]
    with pytest.raises(ValueError):
        history([180] * 4)
    with pytest.raises(ValueError):
        history([201] * 5)

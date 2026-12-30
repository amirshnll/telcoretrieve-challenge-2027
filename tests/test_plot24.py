import pytest

from telco.plot24 import mean_cost, share


def test_chart_uses_the_expected_denominators() -> None:
    assert mean_cost(9985, 100) == 99.85
    assert share(179, 200) == 89.5
    assert share(0, 200) == 0


def test_missing_public_data_never_renders() -> None:
    for tokens, n in [(0, 100), (9985, 99), (-1, 100)]:
        with pytest.raises(ValueError):
            mean_cost(tokens, n)


def test_missing_pairs_never_render() -> None:
    for correct, n in [(201, 200), (10, 100), (-1, 200)]:
        with pytest.raises(ValueError):
            share(correct, n)

import pytest

from telco.plot26 import Metrics, percent


def test_separate_wording_and_type_denominators() -> None:
    row = Metrics(93, 92, 178, 176, 200)
    assert row.values() == (92.5, 89.0, 88.0, 93.0, 92.0)


def test_refuse_impossible_overlap_or_missing_items() -> None:
    for row in (
        Metrics(93, 92, 178, 176, 199),
        Metrics(101, 90, 180, 180, 200),
        Metrics(93, 92, 178, 179, 200),
        Metrics(93, 92, 178, 150, 200),
    ):
        with pytest.raises(ValueError):
            row.values()


def test_rank_percentage_ignores_outside_top_five() -> None:
    assert percent(190, 200) == 95
    for hit, n in ((201, 200), (-1, 200), (0, 0)):
        with pytest.raises(ValueError):
            percent(hit, n)

import pytest

from telco.plot25 import Metrics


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

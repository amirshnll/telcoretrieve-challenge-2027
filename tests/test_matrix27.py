import pytest

from telco.matrix27 import metrics


def test_paired_row_checks_intersection_and_sample_size() -> None:
    assert metrics(190, 185, 180, 200) == (95.0, 92.5, 90.0)
    for counts in ((180, 180, 159, 200), (180, 181, 181, 200), (191, 200, 190, 199)):
        with pytest.raises(ValueError):
            metrics(*counts)

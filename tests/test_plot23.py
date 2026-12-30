import pytest

from telco.plot23 import delta, percent


def test_percentage_and_interval() -> None:
    assert percent(185, 200) == 92.5
    with pytest.raises(ValueError):
        percent(3, 2)
    with pytest.raises(ValueError):
        percent(0, 0)
    assert delta(3, -1.5, 6.5) == (4.5, 3.5)
    with pytest.raises(ValueError):
        delta(2, 3, 4)

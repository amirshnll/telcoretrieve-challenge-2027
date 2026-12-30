import pytest

from telco.audit17 import band, check_balance, distance, sources
from telco.synthesis import Fact


def test_tv_distance() -> None:
    assert distance({"a": 3}, {"a": 1}) == 0
    assert distance({"a": 2}, {"b": 1}) == 1
    assert distance({"a": 1, "b": 1}, {"a": 3, "b": 1}) == 0.25
    with pytest.raises(ValueError):
        distance({}, {"x": 1})
    with pytest.raises(ValueError):
        distance({"a": 1}, {"x": -1})


def test_limits() -> None:
    assert [band(n) for n in (0, 1, 2, 3)] == ["new", "rare", "rare", "frequent"]
    with pytest.raises(ValueError):
        band(-1)
    check_balance([0] * 100 + [3] * 20 + [4] * 50 + [5] * 30, ["TRUE", "FALSE"] * 50)
    with pytest.raises(ValueError):
        check_balance([4] * 200, [])
    f = Fact("d", "23.001", "reference", "Example specification for items", "TS 22.222", "body")
    text = '[1] 3GPP TS 22.222: "Example specification for items".'
    assert sources(f, text) == {"TS 22.222"}
    assert sources(f, text.replace("items", "others")) == set()

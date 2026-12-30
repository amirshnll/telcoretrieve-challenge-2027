import pytest

from telco.run23 import panels


def test_separate_new_and_historical_controls() -> None:
    for key in ("fresh", "alternate"):
        bank, paths = panels(key)
        assert bank == "p23bank/" + key
        assert list(paths) == ["18a", "20c", "21", "22", "23"]
        assert len(set(paths.values())) == 5
        assert paths["23"].name == "p23" + key
    with pytest.raises(ValueError):
        panels("official")

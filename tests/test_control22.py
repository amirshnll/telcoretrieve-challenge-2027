import pytest

from telco.control22 import jobs


def test_controls() -> None:
    for key in ("dev", "blind"):
        a, b = jobs(key)
        assert not a.old and b.old == a.name
        assert a.bank == b.bank == "p22bank/" + key
        assert b.mode == "26"
    with pytest.raises(ValueError):
        jobs("official")

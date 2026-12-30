import pytest

from telco.run22 import resolve, source


def test_groups() -> None:
    assert source("blind") == ("p22bank/blind", "p22blind18a")
    assert source("primary") == ("p20bank/primary", "p20primary18a")
    with pytest.raises(ValueError):
        source("official")


def test_lock() -> None:
    stats: list[dict[str, str | int]] = [
        {"mode": x, "tf": 45, "mc": 48, "cost": 9976} for x in ("compact", "verify", "scope")
    ]
    stats[0]["mc"] = 49
    assert resolve(stats, "compact").mode == "compact"
    with pytest.raises(ValueError):
        resolve(stats, "verify")
    with pytest.raises(ValueError):
        resolve(stats[1:], "verify")

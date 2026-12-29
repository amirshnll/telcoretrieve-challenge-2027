import pytest

from telco.review13 import compact, headline, line, percent, scoreboard


def test_local_dashboard() -> None:
    assert "۹" in headline(False)
    assert "۱۳" in headline(True)
    assert "script>" not in line(["<script>"])
    assert "۵۰" in percent(0.5)
    rows = {
        p: {
            "n": 20.0,
            "correct": 15.0,
            "accuracy": 75.0,
            "mean_tokens": 90.5,
            "tokens": 1810.0,
            "score": 74.1,
        }
        for p in ("9", "10", "11", "12", "13")
    }
    assert "۷۵" in scoreboard(rows)
    assert compact("test", rows).count("<td>") == 7
    with pytest.raises(KeyError):
        scoreboard({})

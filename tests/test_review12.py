import pytest

from telco.review12 import compact, line, summary, title


def test_output() -> None:
    assert "<script>" not in line(["<script>", "OK"])
    assert title(True) != title(False)
    assert "۹" in title(False)
    assert "۱۲" in title(True)
    rows = {
        p: {"n": 20.0, "correct": 15.0, "accuracy": 75.0, "mean_tokens": 90.5, "score": 74.1}
        for p in ("9", "10", "11", "12")
    }
    assert "۷۵" in summary(rows)
    assert compact("test", rows).count("<td>") == 6
    with pytest.raises(KeyError):
        summary({})

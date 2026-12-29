from dataclasses import replace

import pytest

from telco.dashboard import block, entry, metric
from telco.validation import Result, compare


def test_farsi_display_numbers_and_escaped_metadata() -> None:
    assert metric(120.014) == "۱۲۰٫۰۱"
    x = Result("1", "<script>", "field", "mc", "A", "B", 140, 1, 1, False, "compression")
    y = replace(x, answer="A", outcome="correct", tokens=100)
    output = entry(x, y)
    assert "<script>" not in output and "&lt;script&gt;" in output and "اصلاح" in output
    assert "افت" in entry(y, x)
    with pytest.raises(ValueError):
        entry(x, replace(y, key="2"))
    chunk = block("بررسی", [x], [y], compare([x], [y]))
    assert "۱۰۰٫۰۰" in chunk and "بررسی" in chunk and "فشرده" in chunk

from dataclasses import replace

import pytest

from telco.review11 import cells, diagnostic_row, headline, stats
from telco.validation import Result, compare


def test_table_stays_in_phase_order_and_exposes_declines() -> None:
    x = Result("A", "f", "actor", "tf", "TRUE", "TRUE", 100, 1, 1, True, "correct")
    y = replace(x, answer="FALSE", outcome="generator")
    data = {"9": compare([x], [y]), "10": compare([y], [y])}
    assert [s.correct for s in stats(data)] == [1, 0, 0]
    assert "۱۰۰" in cells("<A>", data) and "&lt;A&gt;" in cells("<A>", data)
    assert "نهم" in headline(False) and "یازدهم" in headline(True)
    with pytest.raises(ValueError):
        stats({"9": data["9"], "10": compare([y], [x])})


def test_show_false_positives_first_and_rates() -> None:
    row = diagnostic_row("۹", {"tp": 8, "tn": 2, "fp": 6, "fn": 2})
    assert "۷۵٫۰۰" in row and "۲۰٫۰۰" in row
    with pytest.raises(ValueError):
        diagnostic_row("۹", {"tp": 1, "tn": 0, "fp": 0, "fn": 1})


def test_supplement_never_merges_with_primary_panel() -> None:
    from telco.review11 import extra

    html = extra([42, 42, 49, 63], 72, 15, 1)
    assert "۷۲" in html and "۶۳" in html and "تکمیلی" in html
    with pytest.raises(ValueError):
        extra([42, 42, 49, 63], 72, 15, 0)

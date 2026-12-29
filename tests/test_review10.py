from dataclasses import replace

from telco.review10 import benefit, decision, detail, headers
from telco.validation import Result, compare


def test_dynamic_version_headers_and_case_ids() -> None:
    x = Result("009", "22.100", "definition", "tf", "TRUE", "TRUE", 140, 1, 1, True, "correct")
    y = replace(x, answer="FALSE", outcome="generator")
    out = detail("آزمون", [x], [y], compare([x], [y]), {})
    assert "وضعیت ۱۰" in out and "وضعیت ۸" not in out
    assert "۹" in headers(9, 10)[2] and "۱۰" in headers(9, 10)[3]
    assert "009" in out and "افت" in out
    assert "نهم" in decision(False) and "دهم" in decision(True)


def test_required_accuracy_recovery() -> None:
    assert benefit(120, 120) == 0
    assert 0 < benefit(126, 115) < 1
    assert benefit(115, 126) < 0


def test_supplemental_results_check_evidence_counts_and_totals() -> None:
    import pytest

    from telco.review10 import diagnostic

    output = diagnostic(8, 3, 8, 0, 8, 12, 12, 12)
    assert "۳" in output and "۸" in output and "۱۲" in output
    with pytest.raises(ValueError):
        diagnostic(8, 3, 8, 0, 9, 12, 12, 12)

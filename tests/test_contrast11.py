from dataclasses import replace

import pytest

from telco.contrast11 import compare_three, effective, report_slice, verify_summary
from telco.validation import Result


def case(i: int = 0) -> Result:
    return Result(str(i), str(i), "actor", "tf", "TRUE", "FALSE", 105, 7, 6, False, "compression")


def test_mask_only_skipped_additional_hits() -> None:
    x = effective(case(), 5)
    assert (x.rank, x.support, x.outcome) == (0, 0, "retrieval")
    assert effective(case(), 7) == case()
    assert effective(replace(case(), retained=True, outcome="generator"), 5).outcome == "generator"


def test_reject_misaligned_or_missing_data() -> None:
    x = case()
    groups = ([x], [x], [replace(x, answer="TRUE", outcome="correct")])
    result = compare_three(groups)
    assert result["9"].gained == 1 and result["10"].gained == 1
    assert report_slice(groups, {"0"})["9"].new.correct == 1
    with pytest.raises(ValueError):
        report_slice(groups, {"unknown"})
    with pytest.raises(ValueError):
        compare_three(([x], [case(1)], [x]))


def test_reject_fabricated_submission_measurements() -> None:
    verify_summary(100, 100, 0, None)
    with pytest.raises(ValueError):
        verify_summary(100, 99, 0, None)
    with pytest.raises(ValueError):
        verify_summary(100, 100, 1, None)
    with pytest.raises(ValueError):
        verify_summary(100, 100, 0, 85.0)

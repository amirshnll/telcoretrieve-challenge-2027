from dataclasses import replace

import pytest

from telco.reliability import Record
from telco.report29 import calibration
from telco.validation import Result


def test_only_calibrate_tf_and_validate_label_alignment() -> None:
    x = Result("q", "r", "t", "tf", "TRUE", "TRUE", 89, 0, 0, False, "correct")
    y = replace(x, key="2", truth="FALSE")
    z = replace(x, key="3", kind="mc")
    rows = [
        Record("a", "TRUE", 0.9, 0.8),
        Record("b", "TRUE", 0.7, 0.4),
        Record("c", "A", 0.9, 0.8),
    ]
    stats = calibration([x, y, z], rows)
    assert stats["count"] == 2
    assert stats["brier"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        calibration([x, y, z], rows[:2])
    with pytest.raises(ValueError):
        calibration([x, y], [replace(rows[0], label="FALSE"), rows[1]])


def test_locked_policy() -> None:
    from telco import order29, report29, run29, trial29

    for module in (order29, report29, run29):
        assert vars(module)["locked"] is trial29.locked

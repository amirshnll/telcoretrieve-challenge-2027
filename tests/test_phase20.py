from dataclasses import replace

import pytest

from telco.audit20 import LABELS
from telco.phase20 import distribute, grade_release, slice_panel, summary, validate
from telco.validation import Result

A = Result("A", "23", "actor", "tf", "TRUE", "TRUE", 80, 1, 1, True, "correct")
B = replace(A, key="B", kind="mc", truth="B", answer="A", outcome="generator")
P = {k: [A, B] for k in LABELS}


def test_validate() -> None:
    validate(P, 2)
    assert slice_panel(P, [True, False])["18a"] == [A]
    assert summary(P)["19b"]["correct"] == 1
    assert distribute(P, ["x", "y"])["y"]["20b"]["n"] == 1
    with pytest.raises(ValueError):
        validate(P, 3)
    with pytest.raises(ValueError):
        validate({"18a": [A, B]}, 2)
    with pytest.raises(ValueError):
        validate({**P, "20c": [B, A]}, 2)
    with pytest.raises(ValueError):
        slice_panel(P, [False, False])
    with pytest.raises(ValueError):
        distribute(P, ["a"])


def test_gate() -> None:
    orders = {k: {"first": 30, "same": 90, "all": 24} for k in LABELS}
    orders["20b"] = {"first": 31, "same": 91, "all": 25}
    panel = {**P, "18a": [A, B]}
    report = grade_release("20b", 9984, True, panel, panel, orders, panel)
    assert not report["passed"] and report["tf_delta"] == 0
    assert report["first_delta"] == 1
    with pytest.raises(ValueError):
        grade_release("18a", 9984, True, panel, panel, orders, panel)

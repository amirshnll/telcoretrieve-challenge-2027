from dataclasses import replace

import pytest

from telco.audit27 import changed, preservation
from telco.reconcile import Snapshot
from telco.validation import Result


def test_reordering_keeps_every_parent_doc_and_text() -> None:
    a = Snapshot("q", ["a", "b"], ["one", "two"], "test", "FALSE")
    b = replace(a, ids=["c", "a", "b"], texts=["new", "one", "two"])
    assert preservation(a, b) == "added"
    assert preservation(a, replace(a, ids=["b", "a"], texts=["two", "one"])) == "reordered"
    assert preservation(a, a) == "same"
    for bad in (
        replace(b, texts=["new", "one", "bad"]),
        replace(b, ids=["a", "c", "b"]),
        replace(b, ids=["c", "a"]),
        replace(a, key="other"),
    ):
        with pytest.raises(ValueError):
            preservation(a, bad)


def test_gain_from_one_branch_and_regression_against_another() -> None:
    a = Result("q", "s", "rule", "tf", "TRUE", "TRUE", 89, 1, 1, True, "correct")
    b = replace(a, answer="FALSE")
    assert changed(a, b, a) == "held25"
    assert changed(b, b, a) == "new"
    assert changed(a, a, b) == "lost"
    assert changed(a, b, b) == "lost25"
    with pytest.raises(ValueError):
        changed(a, b, replace(a, key="wrong"))

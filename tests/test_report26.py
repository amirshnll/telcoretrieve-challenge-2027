from dataclasses import replace
from hashlib import sha256

import pytest

from telco.report26 import telemetry, transition
from telco.validation import Result


def test_retrieval_changes_are_not_automatically_answer_changes() -> None:
    a = Result("q", "s", "rule", "tf", "TRUE", "FALSE", 84, 0, 0, False, "retrieval")
    b = replace(a, rank=1, support=2)
    assert transition(a, b) == "recovered.missed"
    assert transition(a, replace(b, answer="TRUE")) == "recovered.fixed"
    assert transition(b, a) == "lost.missed"
    assert transition(b, replace(b, answer="TRUE")) == "present.fixed"


def test_rejects_reordered_queries_and_broken_counts() -> None:
    x = {
        "query": sha256(b"q").hexdigest(),
        "weight": 0.32,
        "depth": 15,
        "count": 11,
        "conflicting_docs": 2,
        "heading": True,
        "rows": 2,
        "numeric": False,
        "seconds": 0.5,
    }
    assert telemetry(["q"], [x])["mean_candidates"] == 11
    with pytest.raises(ValueError):
        telemetry(["bad"], [x])
    with pytest.raises(ValueError):
        telemetry(["q"], [dict(x, count=16)])


def test_locked_policy() -> None:
    from telco import order26, report26, run26, trial25

    for module in (order26, report26, run26):
        assert vars(module)["locked"] is trial25.locked

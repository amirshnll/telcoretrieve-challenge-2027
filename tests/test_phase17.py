from dataclasses import replace
from math import nan

import pytest

from telco.phase17 import aggregate, banding, breakdown, decision, routing
from telco.validation import Result


def test_decision() -> None:
    inputs = ([0.2, 0.3], [0] * 4, [0] * 8, [0, 1], [True, True])
    assert decision(*inputs) == "candidate"
    for lower in ([0.2, 0], [0.2, -1.0]):
        assert decision(lower, *inputs[1:]) == "retain"
    for lo in ([nan, 0.1], [0.3]):
        with pytest.raises(ValueError):
            decision(lo, *inputs[1:])
    assert decision(*inputs[:4], [False, True]) == "retain"
    assert decision(inputs[0], [-1, 0, 2, 3], *inputs[2:]) == "retain"
    assert decision(*inputs[:2], [-1] * 8, *inputs[3:]) == "retain"
    assert decision(*inputs[:3], [-1, 5], inputs[4]) == "retain"


def test_merge_and_breakdown() -> None:
    r = Result("a", "11", "actor", "tf", "TRUE", "TRUE", 100, 1, 1, True, "correct")
    s = replace(r, answer="FALSE", outcome="generator")
    g = {"13": [r], "16": [s], "17": [r]}
    combined = aggregate({"x": g, "y": g})
    assert len({x.key for x in combined["17"]}) == 2
    assert breakdown(combined)["vs16"]["fixed"] == 2
    with pytest.raises(ValueError):
        aggregate({"x": {"17": [r]}})
    with pytest.raises(ValueError):
        aggregate({})


def test_bins() -> None:
    assert [banding(f) for f in (None, 0.0, 0.599, 0.6, 0.86, 1.0)] == [
        "short",
        "low",
        "low",
        "partial",
        "high",
        "high",
    ]
    with pytest.raises(ValueError):
        banding(1.1)
    assert routing(
        [
            "semantic_table",
            "joint",
            "citation",
            "guard_scope",
            "fallback",
            "protect_actor",
            "direct_entity",
        ]
    ) == {
        "semantic": 1,
        "joint": 1,
        "citation": 1,
        "protected": 1,
        "direct": 1,
        "guard": 1,
        "fallback": 1,
    }
    with pytest.raises(ValueError):
        routing(["unknown"])

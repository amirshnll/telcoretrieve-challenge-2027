from dataclasses import replace

import pytest

from telco.phase16 import attribution, decision, merge
from telco.validation import Result
from telco.verify16 import PHASES


def test_gate_fail_closed() -> None:
    assert decision([0.01] * 4, [0] * 2, [0] * 7, [0] * 2) == "candidate"
    for i in range(4):
        lower = [0.01] * 4
        lower[i] = 0.0
        assert decision(lower, [0] * 2, [0] * 7, [0] * 2) == "retain"
    assert decision([0.01] * 4, [0] * 2, [0] * 7, [0, -1]) == "retain"
    with pytest.raises(ValueError):
        decision([1.0] * 4, [1] * 2, [], [1] * 2)
    with pytest.raises(ValueError):
        decision([1.0, float("nan"), 1.0, 1.0], [0] * 2, [0] * 7, [0] * 2)


def test_consistency_partition() -> None:
    a = Result("1", "23", "actor", "tf", "FALSE", "TRUE", 100, 1, 1, True, "generator")
    b = replace(a, answer="FALSE", outcome="correct")
    assert attribution([a], [a], [a], [a])["both_persistent"] == 1
    assert attribution([a], [b], [a], [a])["both_persistent"] == 0
    with pytest.raises(ValueError):
        attribution([a], [b], [a], [replace(a, key="other")])
    group = {k: [a] for k in PHASES if k != "guard"}
    assert len({x.key for x in merge(group, group)["16"]}) == 2
    with pytest.raises(ValueError):
        merge(group, {"16": [a]})

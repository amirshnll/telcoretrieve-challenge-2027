from dataclasses import replace

import pytest

from telco.proof18 import changes, parity, verdict
from telco.reconcile import Snapshot
from telco.validation import Result
from telco.verify18 import PHASES


def test_verdict() -> None:
    assert verdict([185, 183], [0.1, 0.2], [0] * 4, [0, 1]) == "candidate"
    assert verdict([185, 180], [0.1, 0.2], [1] * 4, [2, 1]) == "retain"
    assert verdict([185, 182], [0.1, -0.1], [1] * 4, [2, 1]) == "retain"
    assert verdict([185, 182], [0.1, 0.1], [1] * 4, [2, -1]) == "retain"
    with pytest.raises(ValueError):
        verdict([185], [0.1, 0.2], [1] * 4, [1, 1])


def test_parity() -> None:
    a = Snapshot("x", ["a"], ["a"], "p", "A")
    assert parity([a], [a]) == {"prompts": 0, "answers": 0}
    assert parity([a], [replace(a, prompt="q")]) == {"prompts": 1, "answers": 0}
    with pytest.raises(ValueError):
        parity([a], [replace(a, answer="B")])
    with pytest.raises(ValueError):
        parity([a], [])


def test_changes() -> None:
    a = Result("1", "23", "actor", "mc", "A", "A", 85, 1, 1, True, "correct")
    b = replace(a, answer="B", outcome="generator")
    panel = {p: [a] for p in PHASES}
    alt = {**panel, "18": [b]}
    assert changes(panel, alt)["18"]["lost"] == 1
    with pytest.raises(ValueError):
        changes(panel, {})

from dataclasses import replace
from pathlib import Path

import pytest

from telco.phase15 import decision, load_panel, recovery
from telco.validation import Result


def test_promotion_requires_all_gates() -> None:
    assert decision([0.1, 0.2], [0, 2], [0, 1, 1, 2, 0, 1], [0, 1]) == "candidate"
    for change in (-0.2, 0):
        assert decision([0.1, change], [0, 2], [1] * 6, [0, 1]) == "retain"
    assert decision([0.1, 0.2], [0, 2], [1] * 5 + [-1], [0, 1]) == "retain"
    assert decision([0.1, 0.2], [0, 2], [1] * 6, [0, -1]) == "retain"
    with pytest.raises(ValueError):
        decision([], [], [], [])


def test_recovery_with_new_losses() -> None:
    a = Result("1", "23", "actor", "tf", "TRUE", "TRUE", 100, 1, 1, True, "correct")
    b = replace(a, answer="FALSE", outcome="generator")
    assert recovery([a], [b], [a])["recovered"] == 1
    assert recovery([a], [a], [b])["new_losses"] == 1
    with pytest.raises(ValueError):
        recovery([a], [b], [replace(a, key="2")])


def test_incomplete_panel(tmp_path: Path) -> None:
    (tmp_path / "t.json").write_text('{"rows":{}}')
    with pytest.raises(ValueError):
        load_panel(tmp_path, "t")

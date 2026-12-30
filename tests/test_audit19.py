import json
from dataclasses import replace
from pathlib import Path

import pytest

from telco.audit19 import choose_policy, distances, gate, paired_profile, parity
from telco.reconcile import Snapshot
from telco.study19 import LABELS
from telco.validation import Result


def test_paired() -> None:
    x = Result("1", "23", "actor", "mc", "A", "A", 85, 1, 1, True, "correct")
    y = replace(x, key="2", family="24")
    data = {p: [x, y] for p in LABELS}
    assert paired_profile(data, ["a", "b"])["a"]["19"]["correct"] == 1
    with pytest.raises(ValueError):
        paired_profile(data, ["a"])
    assert distances(["a", "a"], ["a", "b"]) == 0.5
    with pytest.raises(ValueError):
        distances([], ["a"])


def test_parity() -> None:
    s = Snapshot("1", ["d"], ["abc"], "q", "A")
    assert parity([s], [s], "aa", "aa")
    with pytest.raises(ValueError):
        parity([s], [s], "aa", "ab")
    with pytest.raises(ValueError):
        parity([s], [replace(s, prompt="p")], "aa", "aa")


def test_gate() -> None:
    counts = {"17s": 180, "18a": 181, "19": 182}
    assert gate(counts, counts, counts, counts, 9700, True)["passed"]
    assert not gate(counts, {**counts, "19": 179}, counts, counts, 9700, True)["passed"]
    with pytest.raises(ValueError):
        gate(counts, {}, counts, counts, 9700, True)


def test_policy(tmp_path: Path) -> None:
    (tmp_path / "p19choice.json").write_text(json.dumps({"mode": "anchor"}))
    assert choose_policy(tmp_path, "p19").mode == "anchor"
    with pytest.raises(ValueError):
        choose_policy(tmp_path, "bad")

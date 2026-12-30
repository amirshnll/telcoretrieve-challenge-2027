from pathlib import Path

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.nineteen import MODES, Policy
from telco.runner19 import Logged, control, experiments


def test_plan() -> None:
    a = experiments("one", "guide") + experiments("two", "guide")
    assert len(a) == 2 * len(MODES)
    assert len({r.name for r in a}) == len(a)
    for k in ("main", "alt", "official"):
        assert len(experiments(k, "guide")) == 1
    assert experiments("main", "scope")[0].old == "p19/p18ref18"
    assert experiments("official", "scope")[0].bank == ""
    assert len(experiments("history", "scope")) == 9
    assert control("main")[0].mode == "stable" and control("alt")[1].mode == "align"
    with pytest.raises(ValueError):
        experiments("bad", "guide")
    with pytest.raises(ValueError):
        control("bad")


def test_trace(tmp_path: Path) -> None:
    q = ChallengeQuestion("xx", "What is allowed?", {"A": "First", "B": "Second"})
    hits = [SearchResult("A UE shall wait.", 0, {}, "d")]
    path = tmp_path / "log"
    p = Logged(Policy("guide"), path)(q, hits, 4096)
    assert q.question in p.input_prompt and "xx" in path.read_text()

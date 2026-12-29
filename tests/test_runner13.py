from pathlib import Path

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.runner13 import Logged, chosen, plans


def test_freeze_and_batches(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        chosen(tmp_path)
    (tmp_path / "p13decision.json").write_text('{"choice":"focus"}')
    assert chosen(tmp_path) == "focus"
    assert len({x.name for x in plans("practice", "focus")}) == 6
    assert len(plans("history", "focus")) == 7
    assert plans("primary", "focus")[0].old == ""
    assert plans("official", "focus")[0].bank == ""
    with pytest.raises(ValueError):
        plans("unknown", "focus")


def test_routed_and_explicit_replay(tmp_path: Path) -> None:
    q = ChallengeQuestion("xx", "Is the value required?", {})
    hits = [SearchResult("A value is required.", 0, {}, "Rel-19/file::1")]
    journal = tmp_path / "routes.jsonl"
    builder = Logged("focus", journal, True)
    assert q.question in builder(q, hits, 4096).input_prompt
    assert "eleven" in journal.read_text()

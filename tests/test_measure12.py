from pathlib import Path

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.measure12 import Logged, locked, runs


def test_freeze(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        locked(tmp_path)
    p = tmp_path / "p12decision.json"
    p.write_text('{"choice":"safe"}')
    assert locked(tmp_path) == "safe"
    p.write_text('{"choice":"blind"}')
    with pytest.raises(ValueError):
        locked(tmp_path)
    assert len({x.name for x in runs("practice", "safe")}) == 5
    assert len(runs("transfer", "safe")) == 6
    with pytest.raises(ValueError):
        runs("invalid", "lean")


def test_routing_journal(tmp_path: Path) -> None:
    q = ChallengeQuestion("xx", "Is the value required?", {})
    hits = [SearchResult("A value is required.", 0, {}, "Rel-19/file::1")]
    journal = tmp_path / "routes.jsonl"
    builder = Logged("safe", journal)
    assert q.question in builder(q, hits, 4096).input_prompt
    assert "default" in journal.read_text()


def test_refinement_is_explicit() -> None:
    assert not any(x.enhanced for x in runs("practice", "lean"))
    assert [x.name for x in runs("refine", "lean")] == ["p12aligned", "p12completed"]
    assert all(x.enhanced for x in runs("refine", "lean"))
    assert runs("primary", "lean", True)[0].enhanced
    assert not runs("official", "lean", False)[0].enhanced

import json
from pathlib import Path

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.runner14 import Logged, choose, plans
from telco.validation import Result, describe


def test_frozen_plan() -> None:
    assert not plans("primary", "focused")[0].old
    assert plans("official", "short")[0].name == "p14public"
    assert len({r.name for r in plans("history", "short")}) == 6
    assert {r.mode for r in plans("dev", "short")} == {"short", "focused", "matched"}
    with pytest.raises(ValueError):
        plans("bogus", "short")


def test_selection() -> None:
    def one(t: int, a: str) -> Result:
        return Result("1", "23", "actor", "tf", "TRUE", a, t, 1, 1, True, "ok")

    a, b, c = map(describe, ([one(40, "TRUE")], [one(50, "TRUE")], [one(20, "FALSE")]))
    assert choose({"short": a, "focused": b}) == "short"
    assert choose({"short": c, "focused": b}) == "focused"
    with pytest.raises(ValueError):
        choose({"short": b})


def test_record(tmp_path: Path) -> None:
    out = tmp_path / "journal"
    q = ChallengeQuestion(
        "qid", "Which entity must send a release notification to the UE?", {"A": "AMF", "B": "SMF"}
    )
    p = Logged("short", out)(
        q,
        [
            SearchResult(
                "The AMF shall send a release notification to the UE.", 0, {}, "Rel-19/file::1"
            )
        ],
        4096,
    )
    assert q.question in p.input_prompt and json.loads(out.read_text())["route"] == "entity"

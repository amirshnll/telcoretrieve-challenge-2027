import json
from pathlib import Path

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.runner16 import Logged, choose, plans


def test_freeze() -> None:
    dev = plans("dev", "guard")
    assert len({r.name for r in dev}) == 8
    assert {r.bank for r in dev} == {"p14dev", "p10set/practice"}
    assert len(plans("history", "lean")) == 8
    assert not plans("primary", "direct")[0].old
    assert not plans("paired", "direct")[0].old
    assert not plans("official", "direct")[0].bank
    assert plans("matched", "direct")[0].old == "p16ref11"
    with pytest.raises(ValueError):
        plans("bogus", "direct")


def test_priority() -> None:
    scores = {"lean": (92, 45, 1300), "anchor": (92, 45, 1350), "direct": (92, 44, 1000)}
    assert choose(scores) == "lean"
    scores["direct"] = (93, 44, 1550)
    assert choose(scores) == "direct"
    with pytest.raises(ValueError):
        choose({"lean": (92, 45, 1300)})


def test_journal(tmp_path: Path) -> None:
    h = SearchResult(
        "The AMF shall send a release notification to the UE.", 0, {}, "Rel-19/file::1"
    )
    q = ChallengeQuestion("qid", "The AMF has to send a release notification to the UE.", {})
    p = Logged("anchor", tmp_path / "route")(q, [h], 4096)
    assert q.question in p.input_prompt and json.loads((tmp_path / "route").read_text()) == {
        "route": "align_entity",
        "visible": 1,
        "id": "qid",
    }

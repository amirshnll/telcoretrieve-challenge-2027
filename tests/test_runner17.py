import json
from pathlib import Path

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.runner17 import Logged, choose, plans
from telco.semantic17 import Encoder


class Fake:
    def embed(
        self, texts: list[str], is_query: bool = False, apply_prefix: bool = True
    ) -> list[list[float]]:
        return [[1.0, 1.0] for t in texts]


def test_freeze_is_invariant() -> None:
    group = plans("dev", "stable")
    assert len({r.name for r in group}) == 6
    assert {r.bank for r in group} == {"p14dev", "p10set/practice"}
    assert plans("primary", "stable")[0].old == "p17ref16"
    assert not plans("live", "wide")[0].old
    assert not plans("official", "focused")[0].bank
    assert len(plans("history", "wide")) == 9
    scores = {"stable": (90, 40, 1200), "wide": (91, 40, 1000), "focused": (91, 41, 1250)}
    assert choose(scores) == "focused"
    with pytest.raises(ValueError):
        choose({"stable": (90, 40, 1200)})
    with pytest.raises(ValueError):
        plans("bad", "wide")


def test_routing_journal(tmp_path: Path) -> None:
    h = SearchResult("The AMF shall send a release notification to the UE.", 0, {}, "doc")
    q = ChallengeQuestion("qid", "The AMF must send a release notification to the UE.", {})
    p = Logged("focused", tmp_path / "route", Encoder(Fake()))(q, [h], 4096)
    obj = json.loads((tmp_path / "route").read_text())
    assert q.question in p.input_prompt and obj["id"] == "qid" and obj["visible"] == 1
    assert len(obj["scores"]) == 1

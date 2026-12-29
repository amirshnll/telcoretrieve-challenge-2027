import json
from pathlib import Path

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.runner15 import Logged, choose, plans


def test_dev_excludes_all_evaluations() -> None:
    dev = plans("dev", "base")
    assert len(dev) == len({r.name for r in dev}) == 8
    assert {r.bank for r in dev} == {"p14dev", "p10set/practice"}
    assert not plans("primary", "compare")[0].old
    assert not plans("official", "strict")[0].bank
    assert len(plans("history", "compare")) == 8
    with pytest.raises(ValueError):
        plans("bogus", "base")


def test_priority_and_ties() -> None:
    x = {"compare": (90, 40, 1200), "strict": (91, 41, 1800), "compact": (91, 41, 1200)}
    assert choose(x) == "compact"
    x["compare"] = (92, 39, 1900)
    assert choose(x) == "compare"
    with pytest.raises(ValueError):
        choose({"compare": (92, 39, 1900)})


def test_journal(tmp_path: Path) -> None:
    h = SearchResult(
        "The AMF shall send a release notification to the UE.", 0, {}, "Rel-19/file::1"
    )
    q = ChallengeQuestion("qid", "The SMF shall send a release notification to the UE.", {})
    path = tmp_path / "route"
    p = Logged("compare", path)(q, [h], 4096)
    assert (
        q.question in p.input_prompt and json.loads(path.read_text())["route"] == "compare_entity"
    )

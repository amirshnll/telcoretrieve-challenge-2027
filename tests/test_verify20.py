from pathlib import Path

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.eighteen import Policy
from telco.verify20 import Origin, cohort, plan


def test_controls() -> None:
    p, job = plan(Path("x"), "18a")
    assert job.old == "" and job.bank == "p20confirm"
    q = ChallengeQuestion("R", "Is the UE involved?", {})
    hits = [SearchResult("The UE shall activate the timer.", 1.0, {}, "Rel-19/file")]
    assert p(q, hits, 4096) == Policy("align")(q, hits, 4096)
    assert plan(Path("x"), "19b")[1].old == job.name
    assert plan(Path("x"), "19c")[1].mode == "medium"
    with pytest.raises(ValueError):
        plan(Path("x"), "invalid")
    with pytest.raises(ValueError):
        Origin("bad")


def test_cohort() -> None:
    a = cohort([False, True, False], {2})
    assert a == ["positive_form", "mc", "negated"]
    with pytest.raises(ValueError):
        cohort([True], {0})
    with pytest.raises(ValueError):
        cohort([False], {1})

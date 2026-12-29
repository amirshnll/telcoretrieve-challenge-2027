from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.reconcile import Snapshot
from telco.thirteen import Policy
from telco.verification13 import names, schema, verify_snapshot


def test_policy_binding() -> None:
    q = ChallengeQuestion("xx", "Is release required?", {})
    hits = [SearchResult("A value is required.", 0, {}, "Rel-19/file::1")]
    route, prompt = Policy("focus").choose(q, hits, 4096)
    row = Snapshot(
        "xx", [h.doc_id for h in hits], [h.text for h in hits], prompt.input_prompt, "TRUE"
    )
    assert verify_snapshot(q, row, Policy("focus"), 1, route) > 0
    for v, r in ((0, route), (2, route), (1, "other")):
        with pytest.raises(ValueError):
            verify_snapshot(q, row, Policy("focus"), v, r)
    with pytest.raises(ValueError):
        verify_snapshot(q, replace(row, prompt="bad"), Policy("focus"), 1, route)


def test_schema() -> None:
    assert len(names("primary")) == 6
    assert names("official")[-1] == "p13public"
    assert names("prev12")[1] == "p12ref9"
    schema(10, 10, 0, "h", "h")
    with pytest.raises(ValueError):
        schema(10, 9, 0, "h", "h")
    with pytest.raises(ValueError):
        schema(10, 10, 0, "h", "k")

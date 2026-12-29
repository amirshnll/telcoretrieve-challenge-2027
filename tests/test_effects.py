from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.balanced import prompt
from telco.effects import fixed, impact, scenarios
from telco.reconcile import Snapshot


def test_supplement_verifies_unchanged_prefix_and_distinguishes_use() -> None:
    q = ChallengeQuestion(
        "q", "How long is the latency of enhanced DCH?", {"A": "20 ms", "B": "10 ms"}
    )
    hits = [
        SearchResult("Other messages are described elsewhere.", 0, {}, f"Rel-19/file::{i}")
        for i in range(5)
    ]
    a = Snapshot(
        "q",
        [h.doc_id for h in hits],
        [h.text for h in hits],
        prompt(q, hits, 4096).input_prompt,
        "A",
    )
    assert impact(q, a, a) == "none"
    extra = replace(a, ids=a.ids + ["other"], texts=a.texts + ["Unrelated."])
    assert impact(q, a, extra) == "unused"
    assert impact(q, a, replace(extra, prompt="different")) == "used"
    assert impact(q, a, replace(a, ids=list(reversed(a.ids)))) == "drift"


def test_repeated_facts_counted_separately_and_no_duplicate_keys() -> None:
    assert scenarios(1) == {"direct", "bounds"}
    assert scenarios(24) == {"negated_inequality_or_equality", "frame_roles"}
    assert scenarios(14) == {"rephrased", "frame_roles"}
    with pytest.raises(ValueError):
        scenarios(25)
    assert fixed(["q", "k"], ["q", "k"]) == 2
    with pytest.raises(ValueError):
        fixed(["x", "x"], ["x", "x"])
    with pytest.raises(ValueError):
        fixed(["a"], ["b"])

from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion

from telco.reconcile import Snapshot
from telco.validation import Result
from telco.verify19 import Option, alignment, choose, compare_groups, context


def test_context() -> None:
    q = ChallengeQuestion("xx", "What is allowed?", {"A": "First", "B": "Second"})
    assert context(q, "Evidence\n\nWhat is allowed?\nA)First\nB)Second\nLetter only.") == "Evidence"
    assert (
        context(q, "Passages:\nFact\n\nQuestion: What is allowed?\nA. First\nB. Second") == "Fact"
    )
    for x in ("broken", "\n\nWhat is allowed?", "Fact\n\nWhat is allowed?"):
        with pytest.raises(ValueError):
            context(q, x)


def test_alignment() -> None:
    a = Snapshot("1", ["d"], ["abc"], "q", "A")
    assert alignment([a], [replace(a, prompt="new")])["prompts"] == 1
    with pytest.raises(ValueError):
        alignment([a], [replace(a, ids=["a"])])
    with pytest.raises(ValueError):
        alignment([a], [replace(a, answer="B")])


def test_compare() -> None:
    a = Result("1", "23", "actor", "mc", "A", "A", 85, 1, 1, True, "correct")
    assert compare_groups([a], [replace(a, tokens=50)])["lost"] == 0
    with pytest.raises(ValueError):
        compare_groups([a], [])


def test_choose() -> None:
    a = Option("scope", 380, 185, 190, 9999, 36600)
    b = replace(a, mode="guide", correct=381)
    assert choose([a, b]) == "guide"
    assert choose([a, replace(b, public=10000)]) == "scope"
    with pytest.raises(ValueError):
        choose([replace(a, public=10000)])
    with pytest.raises(ValueError):
        choose([a, a])
    with pytest.raises(ValueError):
        choose([replace(a, correct=401)])

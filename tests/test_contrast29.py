from dataclasses import replace
from random import Random

import pytest

from telco.bank22 import validate
from telco.contrast29 import aligned, create, paired
from telco.reconcile import Snapshot
from telco.synthesis import Fact


def test_only_change_one_fact_when_building_opposites() -> None:
    f = Fact(
        "d",
        "23.501",
        "number",
        "The timer shall run for @.",
        "20 ms",
        "The timer shall run for 20 ms.",
    )
    a, b = create(f, (), 1, Random(9))
    assert a.fact == b.fact and a.question != b.question
    assert (a.answer, b.answer) == ("TRUE", "FALSE")
    for row in (a, b):
        validate(row)
    paired([a], [b])
    for bad in (a, replace(b, fact=replace(f, doc="other")), replace(b, question=a.question)):
        with pytest.raises(ValueError):
            paired([a], [bad])


def test_table_changes_order_and_keeps_scope() -> None:
    f = Fact("d", "23.501", "pair", 'rows "Alpha" and "Beta" in "Bits"', "3 / 4", "ref")
    a, b = create(f, (), 0, Random(1))
    assert "3 / 4" in a.question and "4 / 3" in b.question
    assert "Bits" in a.question and "Bits" in b.question


def test_replay_does_not_depend_on_label_or_new_question_text() -> None:
    a = Snapshot("q", ["d"], ["value"], "prompt", "TRUE")
    b = replace(a, key="alt", prompt="other", answer="FALSE")
    aligned(a, b)
    for row in (replace(b, texts=["new"]), replace(b, ids=["other"]), replace(b, ids=[])):
        with pytest.raises(ValueError):
            aligned(a, row)


def test_missing_distractor_fails_closed() -> None:
    f = Fact(
        "d",
        "23.501",
        "rule",
        "The @ shall wait for the user.",
        "UE",
        "The UE shall wait for the user.",
    )
    with pytest.raises(ValueError):
        create(f, ("UE",), 0, Random(1))

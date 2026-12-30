from dataclasses import replace

import pytest

from telco.reconcile import Snapshot
from telco.transfer18 import buckets, category, shift
from telco.validation import Result


def test_observation() -> None:
    x = Snapshot("1", ["a"], ["a"], "p", "A")
    y = replace(x, prompt="q", answer="B")
    assert shift(x, x) == "same"
    assert shift(x, replace(x, prompt="q")) == "prompt"
    assert shift(x, y) == "answer"
    for field in (replace(y, key="2"), replace(y, ids=[]), replace(y, prompt="p")):
        with pytest.raises(ValueError):
            shift(x, field)


def test_categories() -> None:
    assert category("pair") == "ordered"
    assert category("compare_column") == "column"
    assert category("direct_entity") == "prior"
    assert category("protect_actor") == "prior"
    a = Result("1", "23", "actor", "mc", "A", "A", 85, 1, 1, True, "correct")
    b = replace(a, answer="B", outcome="generator")
    assert buckets([b], [a], ["pair"])["ordered"]["fixed"] == 1
    with pytest.raises(ValueError):
        buckets([b], [a], [])

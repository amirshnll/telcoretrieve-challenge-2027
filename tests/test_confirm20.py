from dataclasses import replace

import pytest

from telco.confirm20 import change, select_negated
from telco.language17 import suffix
from telco.synthesis import Fact, Item

F = Fact("d", "23.001", "actor", "send", "UE", "The UE shall send.")
T = Item(F, "The UE shall send." + suffix(F), {}, "TRUE")
U = replace(T, question="The AMF shall send." + suffix(F), answer="FALSE")
M = Item(F, "Who sends?" + suffix(F), {"A": "UE", "B": "AMF", "C": "gNB"}, "A")


def test_holdout() -> None:
    assert change(T, 0).answer == "FALSE"
    assert change(U, 1).answer == "TRUE"
    assert T.question in change(T, 0).question
    with pytest.raises(ValueError):
        change(M, 1)
    with pytest.raises(ValueError):
        change(replace(U, answer="x"), 1)
    with pytest.raises(ValueError):
        select_negated([T, M])


def test_balance() -> None:
    from telco.bank19 import TOPICS

    items = [replace(x, fact=replace(F, kind=k)) for k in TOPICS for x in [T, U, M] * 10]
    mask = select_negated(items)
    assert len(mask) == 50
    assert sum(items[i].answer == "TRUE" for i in mask) == 25
    assert all(not items[i].options for i in mask)
    assert select_negated(items) == mask


def test_native_units() -> None:
    from telco.confirm20 import measurable

    assert measurable("The timer expires after ____.", "8 ms", 4)
    assert measurable("The number of ____ radio frames is specified.", "20 ms", 0)
    assert not measurable("A ____ frame.", "8 ms", 3)
    assert not measurable("The timer is ____.", "0 ms", 0)
    assert not measurable("Interval ____-20.", "8 ms", 0)
    assert not measurable("Timer ____.", "bad", 0)


def test_mixed_negation() -> None:
    items = [
        replace(x, fact=replace(F, kind=k))
        for k in ("actor", "field", "reference", "definition", "reference")
        for x in [T, U] * 10
    ]
    mask = select_negated(items)
    assert len(mask) == 50 and sum(items[i].answer == "TRUE" for i in mask) == 25
    assert sum(items[i].fact.kind == "reference" for i in mask) == 20

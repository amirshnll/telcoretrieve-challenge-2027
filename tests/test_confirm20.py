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

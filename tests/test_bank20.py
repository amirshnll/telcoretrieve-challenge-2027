from dataclasses import replace

import pytest

from telco.bank20 import check_pair, disjoint, perturb
from telco.language17 import suffix
from telco.synthesis import Fact, Item

F = Fact("d", "23.001", "actor", "send the request", "UE", "The UE shall send the request.")
T = Item(F, "The UE shall send the request." + suffix(F), {}, "TRUE")
M = Item(F, "Who shall send the request?" + suffix(F), {"A": "UE", "B": "AMF", "C": "gNB"}, "A")


def test_flip() -> None:
    x = perturb(T, 1)
    assert x.answer == "FALSE" and "not" in x.question and x.question.endswith(suffix(F))
    assert perturb(replace(T, answer="FALSE"), 0).answer == "TRUE"
    with pytest.raises(ValueError):
        check_pair(T, replace(x, answer=T.answer))
    with pytest.raises(ValueError):
        perturb(replace(T, question="broken"), 1)
    with pytest.raises(ValueError):
        perturb(replace(T, answer="x"), 1)


def test_rotation() -> None:
    for i in range(3):
        x = perturb(M, i)
        assert x.answer != "A" and x.options[x.answer] == "UE"
        with pytest.raises(ValueError):
            check_pair(M, replace(x, answer="A"))
    with pytest.raises(ValueError):
        check_pair(M, M)


def test_disjoint() -> None:
    disjoint(["one", "two"], {"three"}, 2)
    for entries in [["one", "one"], ["one"], ["one", "three"]]:
        with pytest.raises(ValueError):
            disjoint(entries, {"three"}, 2)

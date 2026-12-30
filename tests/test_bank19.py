from dataclasses import replace

import pytest

from telco.bank17 import Case
from telco.bank19 import check_mix, extract_claim, reword, rotate
from telco.language17 import phrases, suffix
from telco.synthesis import Fact, Item


def test_reword() -> None:
    f = Fact("d", "23.001", "actor", "send the request", "UE", "The UE shall send the request.")
    a, b = [Item(f, x.replace("@", "AMF") + suffix(f), {}, "FALSE") for x in phrases(f, False, 0)]
    assert extract_claim(a) == "AMF"
    pair = reword(Case(a, b, "actor"), 2)
    assert pair.a.question != pair.b.question and "AMF" in pair.a.question
    with pytest.raises(ValueError):
        extract_claim(replace(a, answer="TRUE"))
    with pytest.raises(ValueError):
        extract_claim(replace(a, question="broken"))


def test_rotate() -> None:
    f = Fact("d", "23.001", "actor", "send the request", "UE", "text")
    x = Item(f, "q", {"A": "UE", "B": "AMF", "C": "SMF"}, "A")
    y = rotate(x, 2)
    assert y.answer != "A" and y.options[y.answer] == "UE"
    with pytest.raises(ValueError):
        rotate(x, 0)
    with pytest.raises(ValueError):
        rotate(replace(x, answer="C"), 1)


def test_mix() -> None:
    check_mix(["actor", "quantity", "field", "definition", "reference"] * 40)
    with pytest.raises(ValueError):
        check_mix(["actor"] * 200)

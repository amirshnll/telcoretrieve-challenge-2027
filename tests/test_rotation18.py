from dataclasses import replace
from random import Random

import pytest

from telco.rotation18 import check, rotate
from telco.synthesis import Fact, Item


def test_rotate() -> None:
    x = Item(
        Fact("a", "23.501", "actor", "x", "AMF", "line"),
        "Which node?",
        {"A": "UPF", "B": "AMF", "C": "SMF"},
        "B",
    )
    y = rotate(x, Random(11))
    assert y == rotate(x, Random(11))
    assert y.answer != "B" and y.options[y.answer] == "AMF"
    assert all(v != y.options[k] for k, v in x.options.items())
    check(x, y)
    with pytest.raises(ValueError):
        rotate(replace(x, options={}), Random(11))
    with pytest.raises(ValueError):
        check(x, x)
    with pytest.raises(ValueError):
        check(x, replace(y, question="Different?"))
    with pytest.raises(ValueError):
        check(x, replace(y, answer="B"))

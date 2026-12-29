from dataclasses import replace
from random import Random

import pytest

from telco.bank15 import construct, validate
from telco.fresh import Example
from telco.synthesis import Fact


def test_polarity_pair() -> None:
    for kind, stem, value, foil in [
        ("definition", "a radio bearer established for signalling", "link", "channel"),
        ("actor", "send the indication to the network", "UE", "AMF"),
        ("field", 'Table 1: Rules, Name "Radio", column "Mode"', "R", "X"),
        ("quantity", "The duration shall be ____.", "20 ms", "50 ms"),
    ]:
        f = Fact("d", "23.401", kind, stem, value, "line")
        for i in range(3):
            a, b = construct(Example(f, (foil,)), [foil], 0, "TRUE", False, i, Random(9))
            assert a.answer == "TRUE" and b.answer == "FALSE" and a.question != b.question
            validate(a, b)
            with pytest.raises(ValueError):
                validate(a, replace(b, answer="TRUE"))


def test_same_content_after_rotation() -> None:
    f = Fact("d", "23.401", "quantity", "The nominal timeout is ____.", "20 ms", "line")
    a, b = construct(Example(f, ()), [], 5, "E", True, 0, Random(3))
    assert a.options["E"] == "0.02 s" and a.answer != b.answer
    validate(a, b)
    with pytest.raises(ValueError):
        validate(a, a)
    with pytest.raises(ValueError):
        validate(a, replace(b, options={**b.options, "D": "23 s"}))

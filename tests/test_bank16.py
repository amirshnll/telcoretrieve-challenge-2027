from dataclasses import replace
from random import Random

import pytest

from telco.bank16 import pair, unambiguous, verify, wording
from telco.fresh import Example
from telco.synthesis import Fact


def test_claims_and_rewrites() -> None:
    for kind, stem, value, foil in [
        ("definition", "a radio bearer established for signalling", "link", "channel"),
        ("actor", "send a release notification to the network", "UE", "AMF"),
        ("field", 'Table 1: Rules, Name "Radio", column "Mode"', "R", "X"),
        ("quantity", "The duration shall be ____.", "20 ms", "50 ms"),
    ]:
        f = Fact("d", "23.401", kind, stem, value, "line")
        for label in ("TRUE", "FALSE"):
            a, b = pair(Example(f, (foil,)), [foil], 0, label, False, Random(9))
            assert a.answer == b.answer == label and a.question != b.question
            assert "____" not in a.question and "Table 1" not in a.question
            verify(a, b)
            with pytest.raises(ValueError):
                verify(a, replace(b, answer="FALSE" if label == "TRUE" else "TRUE"))


def test_conversion_and_wording() -> None:
    f = Fact("d", "23.401", "quantity", "The nominal timeout is ____.", "20 ms", "line")
    a, b = pair(Example(f, ()), [], 5, "E", True, Random(3))
    assert a.options["E"] == "0.02 s" and a.options == b.options
    verify(a, b)
    with pytest.raises(ValueError):
        verify(a, a)
    assert (
        wording("send the request and receive a message")
        != "send the request and receive a message"
    )


def test_field_unique_across_tables() -> None:
    f = Fact(
        "d", "23.401", "field", 'Table 1: Rules, Name "Radio", column "Mode"', "R", "| Radio | R |"
    )
    text = "Table 1: Rules\n| Name | Mode |\n|---|---|\n| Radio | R |"
    assert unambiguous(f, [text])
    assert not unambiguous(f, [text, text.replace("| R |", "| X |")])

from dataclasses import replace

import pytest

from telco.audit12 import perturb, quality, stress, verify_order
from telco.reliability import Record
from telco.synthesis import Fact
from telco.validation import Result


def test_controls() -> None:
    f = Fact(
        doc="Rel-19/file::1",
        spec="23.004",
        standard="TS",
        kind="actor",
        stem="The UE ____ receive the message.",
        value="shall",
        evidence="The UE shall receive the message.",
    )
    assert "may" in perturb(f)
    assert stress('Use "shall" in "The UE ____ receive the message."', f) == (True, False)
    with pytest.raises(ValueError):
        perturb(replace(f, value="should"))


def test_prompt_alignment() -> None:
    a = Record("h", "TRUE", 0.9, 0.8)
    x = Result("1", "23", "actor", "tf", "FALSE", "TRUE", 50, 1, 1, True, "generator")
    verify_order(["q"], ["q"], [a], [x])
    with pytest.raises(ValueError):
        verify_order(["q"], ["b"], [a], [x])
    with pytest.raises(ValueError):
        verify_order(["q"], ["q"], [a], [replace(x, answer="FALSE")])
    result = quality([a], [x])
    assert result["high_confidence_errors"] == 1
    assert result["ece"] == pytest.approx(0.9)

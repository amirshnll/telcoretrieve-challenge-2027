from dataclasses import replace

import pytest

from telco.integrity14 import inspect_label, similarity, verify_pair
from telco.synthesis import Fact, Item


def test_claim_label() -> None:
    f = Fact(
        "d",
        "23.404",
        "actor",
        "return the specified PDU",
        "UE",
        "The UE shall return the specified PDU.",
    )
    row = Item(f, "The UE must return the specified PDU.", {}, "TRUE")
    other = replace(row, question="The UE is required to return the specified PDU.")
    verify_pair(row, other)
    inspect_label(row)
    inspect_label(replace(row, question="The AMF must return the specified PDU.", answer="FALSE"))
    with pytest.raises(ValueError):
        inspect_label(replace(row, answer="FALSE"))
    with pytest.raises(ValueError):
        verify_pair(row, row)
    with pytest.raises(ValueError):
        verify_pair(row, replace(other, answer="FALSE"))


def test_conversion_verification() -> None:
    f = Fact("d", "23.404", "quantity", "The duration is ____.", "10 ms", "The duration is 10 ms.")
    row = Item(f, "The duration is 0.01 s.", {}, "TRUE")
    inspect_label(row)
    with pytest.raises(ValueError):
        inspect_label(replace(row, question="The duration is 0.1 s."))
    mc = replace(
        row,
        question="The duration is what value?",
        options={"A": "0.01 s", "B": "1 s", "C": "3 s"},
        answer="A",
    )
    inspect_label(mc)
    with pytest.raises(ValueError):
        inspect_label(replace(mc, options={**mc.options, "B": "10 ms"}))
    assert similarity("one two three", "two one three") == 1.0

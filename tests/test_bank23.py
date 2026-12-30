from dataclasses import replace

import pytest

from telco.bank23 import available, variant
from telco.synthesis import Fact, Item


def test_reject_reused_fact_and_development_family() -> None:
    f = Fact("d", "23.501", "rule", "s", "AMF", "plain")
    new = Fact("n", "23.503", "rule", "other", "SMF", "statement")
    blocked = [
        replace(new, doc=f.doc),
        replace(new, stem=f.stem),
        replace(new, evidence="PLAIN"),
        replace(new, spec="23.504-2"),
    ]
    assert available([new, *blocked], {f}, {"23.504"}) == [new]


def test_variant_preserves_numeric_claim_and_reference() -> None:
    fact = Fact("d", "23.501", "number", "x", "10 ms", "y")
    text = "The timer shall be 12 ms. (according to 3GPP Rel-19, TS 23.501)"
    item = Item(fact, text, {}, "FALSE")
    revised = variant(item)
    assert revised.answer == "FALSE"
    assert revised.question.endswith("12 ms. (according to 3GPP Rel-19, TS 23.501)")
    assert revised.question != text
    with pytest.raises(ValueError):
        variant(replace(item, question="Invalid"))

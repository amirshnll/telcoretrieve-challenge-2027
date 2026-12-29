from collections import Counter
from random import Random

import pytest

from telco.fresh import form
from telco.label_audit import distribution, infer
from telco.synthesis import Fact


def test_inverse_truth_table() -> None:
    for kind, stem, value, alternatives in [
        ("definition", "a radio channel", "TA", ["B", "C", "D"]),
        ("actor", "send data", "UE", ["ME", "BS", "PCF"]),
        ("field", 'Table 2: test, Name "Key", column "Size"', "1", ["0", "3", "10"]),
        ("quantity", "Earlier 10 ms stages use ____ here.", "10 ms", ["20 ms", "5 ms", "15 ms"]),
    ]:
        verify_templates(kind, stem, value, alternatives)


def verify_templates(kind: str, stem: str, value: str, alternatives: list[str]) -> None:
    f = Fact("doc", "12.345", kind, stem, value, "row")
    for option in ("A", "B", "C", "D", "TRUE", "FALSE"):
        for i in range(4):
            q = form(f, alternatives, option, i, Random(9))
            assert infer(f, q.question, q.options) == option


def test_reject_ambiguous_and_incomplete_distribution() -> None:
    with pytest.raises(ValueError):
        infer(Fact("doc", "12.345", "field", "key", "A", "A"), "Pick one", {"A": "A", "B": "A"})
    with pytest.raises(ValueError):
        distribution(Counter({"A": 1}), 8)
    distribution(Counter({"A": 1, "B": 1, "C": 1, "D": 1, "TRUE": 2, "FALSE": 2}), 8)

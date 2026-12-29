from collections import Counter
from random import Random

import pytest

from telco.bank14 import design, forms, schedule
from telco.fresh import Example
from telco.meaning import measures
from telco.synthesis import Fact


def test_proportions() -> None:
    plan = schedule(2, Random(9))
    assert Counter(n for n, _ in plan) == {0: 100, 3: 20, 4: 50, 5: 30}
    assert Counter(k for n, k in plan if not n) == {"TRUE": 50, "FALSE": 50}


def test_forms() -> None:
    for kind, stem, value, other in [
        ("actor", "send a configuration request", "UE", "AMF"),
        ("field", 'Table 3: Fields, Attribute "type", column "Mode"', "M", "O"),
        ("definition", "a radio resource", "cell", "beam"),
        ("quantity", "The duration shall be ____.", "10 ms", "5 ms"),
    ]:
        f = Fact("d", "23.901", kind, stem, value, "line")
        a, b = forms(f, other, False, 1)
        assert a != b and all(other in s and "____" not in s for s in (a, b))
        assert len(set(forms(f, value, True, 0))) == 2


def test_equivalence() -> None:
    f = Fact("d", "23.901", "quantity", "The duration is ____.", "10 ms", "The duration is 10 ms.")
    a, b = design(Example(f, ()), [], 5, "E", True, Random(3))
    assert a.options == b.options and a.question != b.question
    assert a.options["E"] == "0.01 s"
    assert len({tuple(measures(v)) for v in a.options.values()}) == 5
    with pytest.raises(ValueError):
        design(Example(f, ()), [], 3, "E", True, Random(4))

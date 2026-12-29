from collections import Counter

import pytest

from telco.boundaries import Cases, build
from telco.synthesis import Fact


def test_each_boundary_has_paired_equal_unequal_and_four_letters() -> None:
    row = Cases(
        "19.500",
        "7 ms",
        "the one-way delay",
        "What limit applies?",
        "Which value is the upper limit?",
        0,
    )
    fact = Fact(
        "doc", "19.500", "quantity", "delay", "7 ms", "The one-way delay cannot exceed 7 ms."
    )
    data = row.questions(fact)
    assert len({i.question for i in data}) == 6
    assert Counter(i.answer for i in data) == {"A": 1, "C": 1, "TRUE": 2, "FALSE": 2}
    for i in data:
        if i.options:
            assert len(set(i.options.values())) == 4 and i.options[i.answer] == "7 ms"
    with pytest.raises(ValueError):
        row.questions(Fact("doc", "19.501", "quantity", "delay", "7 ms", "The delay is 7 ms."))


def test_ambiguous_or_missing_facts_stop() -> None:
    with pytest.raises(ValueError):
        build([])

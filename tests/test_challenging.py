from random import Random

import pytest

from telco.challenging import allocate, alternatives, create, verify
from telco.fresh import Example
from telco.synthesis import Fact


def test_nearest_options_and_unique_negatives() -> None:
    f = Fact(
        "doc",
        "12.345",
        "definition",
        "description of the radio bearer.",
        "radio link",
        "radio link description",
    )
    x = Example(f, ())
    pool = ["phone interface", "radio unit", "radio network", "radio block", "Radio link"]
    assert set(alternatives(x, pool, Random(1))) == {"radio unit", "radio network", "radio block"}
    for answer in ("TRUE", "FALSE", "A", "B", "C", "D"):
        for i in range(4):
            q = create(x, pool, answer, i, Random(11))
            assert q.answer == answer
            verify(q)
            if q.options:
                assert q.options[answer] == f.value and len(set(q.options.values())) == 4


def test_numeric_and_table_distractors() -> None:
    x = Example(
        Fact(
            "doc",
            "22.000",
            "quantity",
            "The duration shall be ____.",
            "10 ms",
            "The duration shall be 10 ms.",
        ),
        (),
    )
    assert len(set(alternatives(x, [], Random(1)))) == 3
    for i in range(4):
        for label in ("TRUE", "FALSE", "B"):
            verify(create(x, [], label, i, Random(1)))
    row = Example(
        Fact("doc", "22.000", "field", 'Table 6: Data, AP "UL", column "Size"', "1", "| UL | 1 |"),
        ("2", "3", "4"),
    )
    assert set(alternatives(row, ["5", "6", "7"], Random(5))) == {"2", "3", "4"}
    verify(create(row, [], "FALSE", 0, Random(7)))


def test_disjoint_and_shortfall() -> None:
    with pytest.raises(ValueError):
        allocate([], set(), 200)
    with pytest.raises(ValueError):
        allocate([], set(), 1)

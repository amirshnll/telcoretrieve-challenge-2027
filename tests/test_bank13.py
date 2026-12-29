from dataclasses import replace
from random import Random

import pytest

from telco.bank13 import check_conversion, converted, schedule, unique_pair
from telco.junction import Source
from telco.synthesis import Fact

f = Fact(
    "a",
    "23.111",
    "quantity",
    "The duration is ____ for each slot.",
    "5 ms",
    "The duration is 5 ms for each slot.",
)


def test_conversion() -> None:
    for label in ("TRUE", "FALSE", "A", "D"):
        check_label(label)


def check_label(label: str) -> None:
    item = converted(f, label, Random(9))
    assert ("0.005 s" in item.question + str(item.options)) == (label != "FALSE")
    check_conversion(item)
    with pytest.raises(ValueError):
        check_conversion(replace(item, answer="FALSE" if label == "TRUE" else "TRUE"))
    with pytest.raises(ValueError):
        converted(replace(f, value="10 slots"), label, Random(9))


def test_sampling() -> None:
    assert len(schedule()) == 80
    assert sum(x[1] == "TRUE" for x in schedule()) == 30
    a = Source(f, "1", "3 ms")
    b = Source(replace(f, doc="b", stem="Another ____", evidence="Another 5 ms"), "2", "6 ms")
    assert unique_pair(a, b)
    assert not unique_pair(a, replace(b, number="1"))
    assert not unique_pair(a, replace(b, fact=f))

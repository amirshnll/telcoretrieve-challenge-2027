from dataclasses import replace

import pytest

from telco.isolation12 import consistency, overlapping, split
from telco.reconcile import Snapshot
from telco.validation import Result

x = Result("1", "23", "actor", "tf", "FALSE", "TRUE", 50, 1, 1, True, "generator")
y = replace(x, answer="FALSE", outcome="correct")


def test_source_equality() -> None:
    a = Snapshot("x", ["a"], ["a text"], "Passages:\nshall\n\nQuestion: Q\nA.", "TRUE")
    b = replace(a, prompt=a.prompt + "B.", answer="FALSE")
    c = replace(a, prompt=a.prompt.replace("shall", "may"))
    assert overlapping(a, b, "Q") == (True, True)
    assert overlapping(a, c, "Q") == (True, False)
    with pytest.raises(ValueError):
        overlapping(a, b, "other")


def test_paired_subset() -> None:
    assert split([x], [y], [True])["gained"] == 1
    assert split([x], [y], [False]) == {"n": 0}
    assert consistency([True, False, True], [True, True, True]) == 1
    with pytest.raises(ValueError):
        consistency([True], [True, True])

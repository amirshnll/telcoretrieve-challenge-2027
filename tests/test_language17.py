from dataclasses import replace
from random import Random

import pytest

from telco.language17 import dual, phrases, plan, variation, verify
from telco.synthesis import Fact

A = Fact("1", "23.123", "actor", "send the release message to the UE", "AMF", "a")
B = Fact("2", "23.123", "actor", "notify the target node of a failure", "SMF", "b")


def test_dual_semantics() -> None:
    for size, label in [(0, "FALSE"), (0, "TRUE"), (3, "B"), (4, "A"), (5, "E")]:
        x, y = dual(A, B, size, label, Random(2))
        verify(x, y, B)
        assert x.answer == label and x.question != y.question
        with pytest.raises(ValueError):
            verify(x, replace(y, answer="FALSE" if label != "FALSE" else "TRUE"), B)
        with pytest.raises(ValueError):
            verify(x, y, replace(B, value="MME"))
    for other in (A, replace(B, spec="36.123"), replace(B, kind="definition")):
        with pytest.raises(ValueError):
            dual(A, other, 4, "B", Random(2))


def test_surfaces_and_counts() -> None:
    assert "transmit" in variation(A.stem)
    assert variation("Sender ID and SEND") == "Sender ID and SEND"
    assert len(set(phrases(A, True, 2))) == 2
    for f in (
        A,
        replace(A, kind="definition"),
        replace(A, kind="field", stem='Key "Release", column "Mode"'),
        replace(A, kind="quantity", stem="The timeout is ____", value="10 ms"),
    ):
        for i in range(3):
            a, b = phrases(f, False, i)
            assert a != b and a.count("@") == b.count("@") == 1
    group = plan(1, Random(0))
    assert len(group) == 40 and sum(n > 0 for n, _ in group) == 20
    assert sum(label == "FALSE" for _, label in group) == 10

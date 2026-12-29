from dataclasses import replace

import pytest

from telco.integrity13 import alternatives, decode, evidence_status
from telco.reconcile import Snapshot
from telco.synthesis import Fact
from telco.validation import Result

a = Fact(
    "a",
    "23.111",
    "actor",
    "The UE ____ transmit to the network.",
    "shall",
    "The UE shall transmit to the network.",
)
b = replace(
    a,
    doc="b",
    stem="The core ____ handle the request.",
    evidence="The core shall handle the request.",
)
x = Result("1", "23", "actor", "tf", "FALSE", "TRUE", 50, 1, 1, True, "generator")


def test_alternatives() -> None:
    assert alternatives(a, a.evidence + "\n" + a.evidence.replace("shall", "may")) == {
        "shall",
        "may",
    }
    assert not alternatives(a, b.evidence)
    assert decode([]) == []
    with pytest.raises(ValueError):
        decode([{}])


def test_dual_attribution() -> None:
    t = Snapshot(
        "x",
        ["a", "b"],
        [a.evidence, b.evidence],
        "Passages:\n" + a.evidence + "\n\nQuestion: Q",
        "TRUE",
    )
    assert evidence_status(x, t, [a, b], "Q").outcome == "compression"
    assert evidence_status(x, t, [a, b], "Q").support == 2
    assert evidence_status(x, replace(t, texts=[a.evidence]), [a, b], "Q").outcome == "retrieval"
    complete = replace(t, prompt=t.prompt.replace(a.evidence, a.evidence + "\n" + b.evidence))
    assert evidence_status(x, complete, [a, b], "Q") == replace(x, support=2, rank=2)
    assert evidence_status(x, t, [], "Q") == x

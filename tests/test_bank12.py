from collections import Counter
from dataclasses import replace
from random import Random

import pytest

from telco.bank12 import modal_item, schedule, separate, verify_modal
from telco.synthesis import Fact


def test_strata_and_reconstructed_labels() -> None:
    plan = schedule()
    assert Counter(row[0] for row in plan) == {
        "double": 40,
        "single": 20,
        "force": 20,
        "choice": 20,
    }
    assert Counter(row[1] for row in plan) == {"TRUE": 40, "FALSE": 40, **dict.fromkeys("ABCD", 5)}
    f = Fact(
        "doc",
        "22.100",
        "actor",
        "The UE ____ transmit to the network.",
        "may",
        "The UE may transmit to the network.",
    )
    for kind, label, i in plan:
        item = modal_item(f, kind, label, i, Random(i))
        verify_modal(item, kind)
        with pytest.raises(ValueError):
            verify_modal(replace(item, answer="FALSE" if label == "TRUE" else "TRUE"), kind)


def test_old_families_or_reused_evidence_blocked() -> None:
    f = Fact(
        "doc", "22.100", "actor", "Transmit the packet", "UE", "The UE shall transmit the packet."
    )
    separate([f], set(), set())
    for rows, dev, prior in (
        ([f], {f.family}, set()),
        ([f], set(), {f}),
        ([f, replace(f, doc="other")], set(), set()),
    ):
        with pytest.raises(ValueError):
            separate(rows, dev, prior)

from dataclasses import replace

import pytest

from telco.audit26 import partition, verify
from telco.reconcile import Snapshot
from telco.validation import Result


def test_reject_duplicate_misaligned_or_out_of_scope_hits() -> None:
    query = "What is in clause 4.1 of TS 38.101-1?"
    doc = "Rel-19/38_series/38101-1.md::otel-0.6b::2"
    a = Snapshot("x", [doc], ["## 4.1 Example"], "Prompt", "A")
    assert verify(query, a)["heading"]
    for bad in (
        replace(a, ids=[]),
        replace(a, ids=[doc.replace("-1.", "-2.")]),
        replace(a, ids=[doc, doc], texts=["a", "b"]),
        replace(a, texts=[]),
    ):
        with pytest.raises(ValueError):
            verify(query, bad)


def test_group_by_disjoint_families() -> None:
    row = Result("q", "s", "rule", "tf", "TRUE", "TRUE", 89, 1, 1, True, "correct")
    assert (
        partition([row, replace(row, family="t", answer="FALSE")], {"s"})["outside"]["correct"] == 0
    )
    with pytest.raises(ValueError):
        partition([row], {"s"})

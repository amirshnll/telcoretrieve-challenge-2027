from dataclasses import replace

import pytest
from open_telco_rag.types import SearchResult

from telco.fusion27 import Fusion, combine

Q = "What appears in clause 4.1 (according to 3GPP Rel-19, TS 23.501)"


def hit(i: int, text: str) -> SearchResult:
    return SearchResult(text, 0.0, {}, f"Rel-19/23_series/23501-j00.md::otel-0.6b::{i}")


def test_parent_keeps_tail_unless_stronger_proof_exists() -> None:
    old = [hit(i, "Reference " + str(i)) for i in range(9)]
    new = hit(12, "## 4.1 What appears in this clause")
    choice = combine(Q, old, [new, old[1]])
    assert choice.hits == [new, *old]
    assert choice.reason == "promoted"
    assert combine(Q, old, [hit(13, "## 4.10 wrong")]).hits == old
    assert combine(Q, old, [old[1]]).hits == old


def test_reject_cross_standard_and_changed_text() -> None:
    first = hit(0, "intro")
    wrong = replace(first, doc_id=first.doc_id.replace("23501", "23502"))
    with pytest.raises(ValueError):
        combine(Q, [first], [wrong])
    with pytest.raises(ValueError):
        combine(Q, [first], [replace(first, text="other")])


def test_conflict_blocks_promotion() -> None:
    q = "When active, the timer shall expire after 20 ms."
    a, b = hit(1, q), hit(2, q.replace("20", "30"))
    old = [hit(0, "Summary"), a]
    choice = combine(q, old, [b])
    assert choice.hits == old and choice.reason == "conflict"


def test_retain_exact_parent_and_skip_uncited() -> None:
    ordered = [hit(1, "## 4.1 Relevant"), hit(2, "See clause 4.1")]
    assert combine(Q, ordered, ordered[::-1]).hits == ordered

    def forbidden(q: str) -> list[SearchResult]:
        raise AssertionError(q)

    assert Fusion(lambda _: ordered, forbidden)("General question") == ordered


def test_promote_two_rows_over_one() -> None:
    question = "For the column Rx, list entries for Alpha and Beta"
    table = "| Name | Rx |\n|---|---|\n| Alpha | 12 |"
    a, b = hit(1, table), hit(2, table + "\n| Beta | 34 |")
    assert combine(question, [a], [b]).hits == [b, a]

import pytest
from open_telco_rag.types import SearchResult

from telco.evidence11 import combine, include, joint, linked, narrow, parts


def hit(text: str, key: str = "a") -> SearchResult:
    return SearchResult(text, 0, {}, "Rel-19/file::" + key)


def test_same_document_link_and_bad_suffix() -> None:
    first = "Table 1: Rules\n| Procedure | Reference |\n|---|---|\n| Release | Table 4 |"
    last = "Table 4: Codes\n| Procedure | Code |\n|---|---|\n| Release | 110 |"
    q = 'Which code applies to "Release" in Table 1?'
    assert "110" in linked(q, [hit(first), hit(last, "b")])
    assert not linked(q, [hit(first.replace("Table 4", "Table 4.7I-1")), hit(last)])
    assert not linked(q, [hit(first)])


def test_two_sources_and_no_mixed_reference() -> None:
    x = 'clause 5.3 uses "may" in "The UE ____ transmit to the network."'
    y = 'clause 4.1 uses "shall" in "The core ____ accept messages from the UE."'
    stem = f"Both are accurate: {x} and {y}."
    assert len(parts(stem)) == 2
    assert not parts(x)
    a = hit("The UE shall transmit to the network.")
    b = hit("The core shall accept messages from the UE.", "b")
    assert a.text in joint(stem, [a, b]) and b.text in joint(stem, [a, b])
    assert not joint(stem, [a])
    assert not parts(stem + " and clause 9.3 applies.")


def test_selective_extra_search_and_deduplication() -> None:
    assert not narrow("How long is a speech frame for a rate change?")
    assert narrow('Which word completes "The device ____ transmit the message."?')
    assert not narrow("How long is one transmission?")
    assert include("The equipment shall transmit.", ["The equipment shall transmit."])
    assert not include("", ["None"])
    a, b = hit("first"), hit("second", "b")
    assert combine([a], [a, b]) == [a, b]
    with pytest.raises(ValueError):
        combine([a], [SearchResult("other", 0, {}, "notrel19")])

from open_telco_rag.types import SearchResult

from telco.align15 import align, match, units
from telco.ground14 import Evidence


def hit(s: str) -> SearchResult:
    return SearchResult(s, 0, {}, "Rel-19/document::1")


def test_term_scope() -> None:
    evidence = Evidence("**radio link:** connection between two radio peers.", "radio link", "Term")
    for question in (
        "The term radio path refers to connection between two radio peers.",
        'The definition of "radio path" is "connection between two radio peers".',
        "radio path is defined as connection between two radio peers.",
    ):
        assert match(question, evidence) == "radio path"
    assert not match("The term path is not a connection between two radio peers.", evidence)
    assert not match(
        "The term path means connection between two radio peers unless blocked.", evidence
    )
    assert not match(
        "The term path means connection between two radio peers or an endpoint.", evidence
    )


def test_actor_alignment() -> None:
    h = hit("The AMF shall send a release notification to the UE.")
    for stem in (
        "The SMF shall send a release notification to the UE.",
        "It is the SMF that must send a release notification to the UE.",
        "The SMF is required to send a release notification to the UE.",
    ):
        pair = align(stem, [h])
        assert pair and pair.source == "AMF" and pair.claim == "SMF"
    assert not align("The SMF must not send a release notification to the UE.", [h])
    assert not align(
        "The SMF must send a release notification to the UE.",
        [h, hit("The CU shall send a release notification to the UE.")],
    )


def test_numbers_with_scope() -> None:
    h = hit("The timer for link recovery shall be 80 ms.")
    x = units("The timer for link recovery shall be 0.08 s.", [h])
    assert x and x.claim == "0.08 s" and x.source == "0.08 s"
    for text in (
        "The timer for link recovery shall be 80 bits.",
        "The timer for link recovery shall be 0.08 s or 0.1 s.",
        "The timer for link recovery shall not be 80 ms.",
        "The timer for link recovery shall be 0.08 s if requested.",
    ):
        assert not units(text, [h])
    assert not units(
        "The timer for link recovery shall be 80 ms.",
        [h, hit("The timer for link recovery shall be 90 ms.")],
    )


def test_table_alignment() -> None:
    h = hit("Table 1: Rules\n| Key | Mode |\n|---|---|\n| Release | R |")
    pair = align("In Table 1, the Mode of Release is X.", [h])
    assert pair and (pair.source, pair.claim) == ("R", "X")
    assert not align("In Table 1, the Mode of Release is not X.", [h])

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.window import denied, excerpt, make, route


def test_excerpt_anchors_measurements_and_guarded_exceptions() -> None:
    q = ChallengeQuestion("q", "How long does the retry timer run?", {})
    text = (
        "Optional services include "
        + ("a very long list of different radio access functions, " * 8)
        + "the retry timer lasts 10 ms after failure."
    )
    body = excerpt(q, text, 26)
    assert count_tokens(body) <= 26 and "10 ms" in body and "retry timer" in body
    for extra in (
        " Unless roaming is enabled.",
        " However, this excludes idle mode.",
        " This must not expire.",
    ):
        assert excerpt(q, text + extra, 26) == text + extra
    assert excerpt(q, "| Cell | Value |", 1) == "| Cell | Value |"


def test_scope_does_not_invert_modals_or_quoted_negation() -> None:
    assert denied('It is incorrect to give "UE" as the actor.')
    assert denied('The entry is not "Idle".')
    assert not denied("The UE must not signal.")
    assert not denied("The value is not less than 10.")
    assert not denied('The label is "not available".')
    assert not denied("The user is not allowed to start access.")
    assert not denied("The UE is not required to wait.")


def test_one_complete_prompt_and_routes() -> None:
    hits = [
        SearchResult("A radio frame lasts 10 ms.", 0, {}, f"Rel-19/file::{i}") for i in range(7)
    ]
    q = ChallengeQuestion("q", 'The duration is not "5 ms".', {})
    p = make(44)(q, hits, 4096)
    assert q.question in p.input_prompt and "TRUE" in p.input_prompt and "FALSE" in p.input_prompt
    assert (
        len(route(q.question, hits)) == 5
        and len(route("Can the codec switch rate per frame?", hits)) == 7
    )
    with pytest.raises(ValueError):
        make(44)(q, hits, 2)

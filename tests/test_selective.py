import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.conditional import conditional
from telco.selective import boundary, explicit, prompt


def test_inclusive_and_strict_bounds() -> None:
    assert boundary("no more than 3 s") == "<="
    assert boundary("at least 2 frames") == ">="
    assert boundary("less than 2") == "<"
    assert boundary("above 2 and below 5") == ""
    assert boundary("not less than 10 ms") == ">="
    assert boundary("not above 20") == ""


def test_copy_and_conversion() -> None:
    assert explicit("How long is the ____ message?", "UE sends it")
    assert explicit("Express in seconds", "The delay is 30 ms.")
    assert explicit(
        "Accordingly the message can only be sent once", "The message can only be sent once."
    )
    assert not explicit("What is the maximum?", "The interval is 10 ms.")


def test_matching_literal_and_short_form() -> None:
    q = ChallengeQuestion(
        "q", "The registration request shall include the identity of the subscriber.", {}
    )
    hits = [SearchResult(q.question, 0, {}, "Rel-19/file::1")]
    assert prompt(q, hits, 4096) == conditional(q, hits, 4096)
    claim = ChallengeQuestion("q", "The latency is no more than 3 ms.", {})
    p = prompt(claim, [SearchResult("The allowed delay is 3 ms.", 0, {}, "Rel-19/file::1")], 4096)
    assert "<=" in p.input_prompt and claim.question in p.input_prompt
    with pytest.raises(ValueError):
        prompt(claim, hits, 1)

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.fourteen import Policy, augment, signal
from telco.thirteen import Policy as Previous


def hit(s: str, k: str = "1") -> SearchResult:
    return SearchResult(s, 0, {}, "Rel-19/file::" + k)


def test_unique_and_full_question() -> None:
    h = hit("**access point:** a node on the wireless access network.")
    q = ChallengeQuestion(
        "qid",
        "Which term describes a node on the wireless access network? (according to 3GPP Rel-19, TS"
        " 23.501 v19.2.0)",
        {"A": "server", "B": "access point", "C": "tunnel"},
    )
    name, p = Policy("focused").choose(q, [h], 4096)
    assert name == "definition" and q.question in p.input_prompt and "C. tunnel" in p.input_prompt
    assert "access point" in p.input_prompt and "Term:" in p.input_prompt
    with pytest.raises(ValueError):
        Policy("focused")(q, [h], 1)
    with pytest.raises(ValueError):
        Policy("other")
    with pytest.raises(ValueError):
        Policy("short")(q, [], 4096)


def test_conversion_requires_compatible_measure() -> None:
    q = ChallengeQuestion("id", "The nominal timer duration is 0.02 s.", {})
    h = hit("The nominal timer duration is 20 ms.")
    route, p = Policy("short").choose(q, [h], 4096)
    assert route == "units" and "0.02 s" in p.input_prompt and "20 ms" in p.input_prompt
    assert signal("The duration is 0.2 s.", {}) == "numeric"


def test_prior_preserved_for_modal() -> None:
    q = ChallengeQuestion(
        "x", 'It is false that "may" is not used in "The UE ____ transmit the message.".', {}
    )
    h = hit("The UE shall transmit the message.")
    assert Policy("focused")(q, [h], 4096) == Previous("focus")(q, [h], 4096)


def test_augmentation_is_append_only() -> None:
    a, b = hit("First"), hit("Second", "2")
    assert augment([a], [a, b, b]) == [a, b]
    with pytest.raises(ValueError):
        augment([a], [SearchResult("Other", 0, {}, "other")])

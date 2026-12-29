from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.balanced import literal, prompt
from telco.ninth import prompt as concise
from telco.selective import prompt as careful


def test_local_match_does_not_make_long_paraphrase_literal() -> None:
    text = "The user equipment shall send a measurement report."
    assert literal(text, text)
    assert not literal(
        "Which unit shall send a measurement report when a handover has been cancelled?", text
    )
    assert literal(
        "The source can send the message to the target.",
        "The device can send the message to the target.",
    )


def test_selective_boundary_and_cloze() -> None:
    hits = [
        SearchResult("A frame lasts 10 ms and contains ten subframes.", 0, {}, "Rel-19/file::1")
    ]
    for s in ("A frame lasts at least 5 ms.", "A frame lasts ____ ms."):
        q = ChallengeQuestion("q", s, {})
        assert prompt(q, hits, 4096) == careful(q, hits, 4096)
    mc = ChallengeQuestion("q", "How long does each frame last?", {"A": "10 ms", "B": "20 ms"})
    assert prompt(mc, hits, 4096) == concise(mc, hits, 4096)


def test_explicit_cross_reference_requires_detailed_prompt() -> None:
    from telco.conditional import conditional

    q = ChallengeQuestion(
        "q", "Which node is responsible as specified in subclause 5.2.1?", {"A": "UE", "B": "ME"}
    )
    hits = [
        SearchResult(
            "### 5.2.1 Emergency procedure\nThe UE initiates emergency access.",
            0,
            {},
            "Rel-19/file::1",
        )
    ]
    assert prompt(q, hits, 4096) == conditional(q, hits, 4096)


def test_passive_reference_without_as() -> None:
    from telco.conditional import conditional

    q = ChallengeQuestion(
        "q",
        "Which node is subject to procedures specified in subclause 5.2.1?",
        {"A": "UE", "B": "ME"},
    )
    hits = [
        SearchResult(
            "### 5.2.1 Emergency procedure\nThe UE initiates emergency access.",
            0,
            {},
            "Rel-19/file::1",
        )
    ]
    assert prompt(q, hits, 4096) == conditional(q, hits, 4096)

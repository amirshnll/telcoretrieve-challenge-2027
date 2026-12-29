import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.fifteen import Policy, gate
from telco.thirteen import Policy as Prior


def test_grounding_is_not_a_label() -> None:
    h = SearchResult(
        "The AMF shall send a release notification to the UE.", 0, {}, "Rel-19/file::1"
    )
    for subject in ("SMF", "AMF"):
        q = ChallengeQuestion(
            "qid", f"The {subject} must send a release notification to the UE.", {}
        )
        name, p = Policy("compare").choose(q, [h], 4096)
        assert name == "compare_entity" and q.question in p.input_prompt and "AMF" in p.input_prompt
        assert p.input_prompt.endswith("TRUE or FALSE?")
        assert Policy("base")(q, [h], 4096) == Prior("focus")(q, [h], 4096)
        with pytest.raises(ValueError):
            Policy("compare")(q, [h], 1)
        with pytest.raises(ValueError):
            Policy("compare")(q, [], 4096)
    with pytest.raises(ValueError):
        Policy("unknown")


def test_old_modal_and_double_scope() -> None:
    q = ChallengeQuestion(
        "x", 'It is false that "may" is not used in "The UE ____ transmit the message.".', {}
    )
    h = SearchResult("The UE shall transmit the message.", 0, {}, "Rel-19/file::1")
    for mode in ("compare", "strict", "compact"):
        assert Policy(mode)(q, [h], 4096) == Prior("focus")(q, [h], 4096)
    assert gate('The definition of "term" is "example".') == "quoted"
    assert gate("The UE shall not remove it unless instructed.") == "scope"
    assert gate("Which network node establishes a session?") == "open"


def test_numeric_choice_preserves_all_options() -> None:
    q = ChallengeQuestion(
        "x", "The nominal timeout is what value?", {"A": "0.02 s", "B": "0.5 s", "C": "1 s"}
    )
    h = SearchResult("The nominal timeout is 20 ms.", 0, {}, "Rel-19/file::1")
    name, p = Policy("compact").choose(q, [h], 4096)
    assert (
        name == "mc_units"
        and "20 ms" in p.input_prompt
        and all(v in p.input_prompt for v in q.options.values())
    )

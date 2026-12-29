import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.polarity import bind, build, expand, scope


def test_distinguish_quoted_and_double_negation() -> None:
    assert scope('It is incorrect to say that "may" does not fill the blank.') == 2
    assert scope("It is not true that X is not Y.") == 2
    assert scope('The word in "the device shall not notify" is not "may".') == 1
    assert scope("The user shall not activate unless authorized.") is None
    assert scope("The UE must not signal it.") is None
    assert scope("It is not impossible.") is None


def test_bind_unique_original_and_reject_conflicts() -> None:
    q = 'Which word completes "The UE ____ transmit to the network."?'
    a = "The UE shall transmit to the network."
    assert bind(q, [a]) == a
    assert bind(q, [a, a.replace("shall", "should")]) == ""
    assert not bind(q, ["The UE shall not transmit to the network."])
    assert not bind(q, ["Another UE shall transmit to the network."])


def test_expand_has_matched_length_and_reverse_order() -> None:
    a = "The UE shall transmit to the network."
    b = "The UE may contact the home network."
    x = expand(a, [a, b], "What can the UE transmit to the network?", False)
    y = expand(a, [a, b], "What can the UE transmit to the network?", True)
    assert x.splitlines() == [a, b] and y.splitlines() == [b, a]
    assert expand(a, [a], "What can the UE transmit?", False) == a


def test_prompt_never_replaces_question_or_synthesizes_answer() -> None:
    q = ChallengeQuestion(
        "ID",
        'It is not true that the word in "The UE ____ transmit to the network." is not "shall".',
        {},
    )
    hits = [SearchResult("The UE shall transmit to the network.", 0, {}, "source")]
    for mode in ("short", "scope", "focus", "long", "reverse"):
        p = build(mode)(q, hits, 4096)
        assert q.question in p.input_prompt and p.n_tokens == count_tokens(p.input_prompt)
        assert "TRUE" in p.input_prompt and "FALSE" in p.input_prompt
        with pytest.raises(ValueError):
            build(mode)(q, hits, 3)
    with pytest.raises(ValueError):
        build("oracle")

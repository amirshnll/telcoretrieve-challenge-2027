import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.eleven import policy
from telco.thirteen import Policy, bound, claim


def hit(s: str) -> SearchResult:
    return SearchResult(s, 0, {}, "Rel-19/file::1")


def test_claim_scope() -> None:
    assert claim('It is incorrect to give "1" as the "Code" entry for "K".') == ("1", True)
    assert claim('For the code, the stated answer is not "1".') == ("1", True)
    assert claim('"A" is the "Type" entry for "key".') == ("A", False)
    assert claim('The duration is "3 s".') == ("3 s", False)
    assert not claim('The UE shall not use "a" unless ready.')
    assert not claim('It is not true that the value is not "a".')


def test_independent_double_and_default() -> None:
    a = hit("The UE shall transmit the message.")
    q = ChallengeQuestion(
        "xx", 'It is false that "may" is not used in "The UE ____ transmit the message.".', {}
    )
    assert Policy("base").choose(q, [a], 4096)[0] == "double"
    assert Policy("base")(q, [a], 4096) != policy("neg")(q, [a], 4096)
    other = ChallengeQuestion("xy", "Is a message mandatory?", {})
    assert Policy("focus")(other, [a], 4096) == policy("neg")(other, [a], 4096)
    with pytest.raises(ValueError):
        Policy("wrong")
    with pytest.raises(ValueError):
        Policy("focus")(q, [a], 2)


def test_table_and_negative() -> None:
    a = hit("Table 1: Rules\n| Key | Code |\n|---|---|\n| Release | 110 |")
    q = ChallengeQuestion(
        "x", 'It is incorrect to give "120" as the "Code" entry for "Release" in Table 1.', {}
    )
    name, p = Policy("focus").choose(q, [a], 4096)
    assert name == "column" and "110" in p.input_prompt and "different" in p.input_prompt
    assert Policy("focus").choose(q, [a, hit(a.text.replace("110", "120"))], 4096)[0] == "conflict"
    assert not bound("x " * 200)
    assert bound("a")
    assert not bound(" ")


def test_converted_and_joint() -> None:
    a = hit("The duration is 5 ms per slot.")
    q = ChallengeQuestion(
        "x",
        'The missing measurement in "The duration is [value] per slot." equals "0.05 s" after unit'
        " conversion.",
        {},
    )
    assert "0.005 s" in Policy("source")(q, [a], 4096).input_prompt
    q = ChallengeQuestion(
        "p",
        'Both entries are exact: clause 5 uses "may" in "The UE ____ transmit the message." and'
        ' clause 6 uses "shall" in "The core ____ handle the request.".',
        {},
    )
    hits = [hit("The UE shall transmit the message."), hit("The core shall handle the request.")]
    assert Policy("focus").choose(q, hits, 4096)[0] == "dual"
    assert all(h.text in Policy("focus")(q, hits, 4096).input_prompt for h in hits)

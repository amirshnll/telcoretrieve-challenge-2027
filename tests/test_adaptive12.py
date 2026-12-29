import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.adaptive12 import Router, compress, conflicts
from telco.balanced import prompt


def hit(s: str) -> SearchResult:
    return SearchResult(s, 0, {}, "Rel-19/file::1")


gap = "The UE ____ transmit to the network."
a = hit(gap.replace("____", "shall"))
b = hit(gap.replace("____", "may"))


def test_denial_and_disagreement() -> None:
    q = ChallengeQuestion("q", f'It is not correct that "shall" is not used in "{gap}".', {})
    r = Router("safe")
    assert r.choose(q, [a], 4096)[0] == "double"
    assert r.choose(q, [a, b], 4096)[0] == "conflict"
    assert conflicts(q.question, [hit(a.text + "\n" + b.text)])
    assert not conflicts(q.question, [a, a])
    assert not conflicts(q.question, [a, hit("An unrelated device may transmit.")])
    with pytest.raises(ValueError):
        r(q, [a], 5)


def test_table_disagreement() -> None:
    q = 'Which code applies to "Release" in Table 4?'
    table = "Table 4: Codes\n| Procedure | Code |\n|---|---|\n| Release | 110 |"
    assert conflicts(q, [hit(table), hit(table.replace("110", "120"))])
    assert not conflicts(q, [hit(table), hit(table.replace("Release", "Attach"))])


def test_fallback() -> None:
    q = ChallengeQuestion("q", 'The value is not "mandatory".', {})
    for name in ("guard", "safe", "lean"):
        assert Router(name)(q, [a], 4096) == prompt(q, [a], 4096)
    with pytest.raises(ValueError):
        Router("other")
    with pytest.raises(ValueError):
        Router("safe")(q, [], 4096)
    assert compress("safe", "a", "a")
    assert not compress("safe", "ab", "a")
    assert compress("lean", "ab", "a")
    assert not compress("guard", "a", "a")


def test_pair() -> None:
    q = ChallengeQuestion(
        "q",
        f'Both entries are exact: clause 5 uses "may" in "{gap}" and clause 6 uses "shall" in "The'
        ' core ____ handle the request.".',
        {},
    )
    c = hit("The core shall handle the request.")
    r = Router("lean")
    assert r.choose(q, [a, c], 4096)[0] == "pair"
    assert r.choose(q, [a], 4096)[0] == "default"
    assert r.choose(q, [a, b, c], 4096)[0] == "conflict"
    assert "shall" in r(q, [a, c], 4096).input_prompt

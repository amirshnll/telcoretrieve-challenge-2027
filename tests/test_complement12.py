from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.complement12 import Specialist, align, complete


def hit(s: str, i: int) -> SearchResult:
    return SearchResult(s, 0, {}, f"Rel-19/file::{i}")


def test_recover_missing_second_clause() -> None:
    x = 'clause 5 uses "shall" in "The UE ____ receive the message."'
    y = 'clause 6 uses "may" in "The node ____ route the message."'
    q = ChallengeQuestion("xx", f"Both entries are exact: {x} and {y}.", {})
    a = hit("The UE shall receive the message.", 1)
    b = hit("The node shall route the message.", 2)
    c = hit("The UE may receive the message.", 3)
    assert complete(q.question, [a], lambda s: [b, c]) == [a, b]
    assert complete(q.question, [a, b], lambda s: [c]) == [a, b]
    assert complete("How long?", [a], lambda s: [b]) == [a]
    assert align(x, a.text) == ("shall", "shall")
    assert align(y, b.text) == ("shall", "may")
    assert Specialist("safe").choose(q, [a, b], 4096)[0] == "aligned"
    assert Specialist("safe").choose(q, [a, c, b], 4096)[0] == "conflict"


def test_column_identity() -> None:
    t = "Table 1: Rules\n| Attribute name | Data type | Presence |\n| Release | Code | M |"
    q = 'Table 1: Rules, Attribute name "Release", column "Data type" reads "Mode"'
    assert align(q, t) == ("Code", "Mode")
    assert not align(q.replace("Release", "Attach"), t)
    assert not align(q.replace("Data type", "Type"), t)
    assert not align(q, t.replace("Presence", "Data type"))
    assert not align(q, "no data")

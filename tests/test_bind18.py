from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.bind18 import assignment, citation_id, column, ordered, quantities


def hit(s: str) -> SearchResult:
    return SearchResult(s, 1.0, {}, "doc")


def test_ordered_terms_and_actors() -> None:
    a = "The AMF shall send a release notification before handover."
    b = "The SMF shall store session parameters after activation."
    u = "**active timer:** timer used while a user is connected."
    v = "**local identity:** identifier provided by the serving network."
    x = ordered(
        "Which pair applies to (1) transmit a release notification before handover and "
        "(2) store session parameters after activation?",
        [hit(b + "\n" + a)],
    )
    assert x and x.values == ("AMF", "SMF")
    y = ordered(
        "Consider two items: first, identifier provided by the serving network; "
        "second, timer used while a user is connected. Which terms apply?",
        [hit(u + "\n" + v)],
    )
    assert y and y.values == ("local identity", "active timer")
    assert not ordered("What about handover?", [hit(a)])
    assert not ordered(
        "First, send a release notification before handover; "
        "second, store session parameters after activation.",
        [hit(a)],
    )


def test_actor_ambiguity() -> None:
    a = "The AMF shall send a release notification before handover."
    s = "Which entity must transmit a release notification before handover?"
    z = assignment(s, [hit(a)])
    assert z and z.values == ("AMF",)
    assert not assignment(s, [hit(a), hit(a.replace("AMF", "MME"))])
    assert not assignment(s.replace("must", "must not"), [hit(a)])
    assert not assignment(s.replace("before", "after"), [hit(a)])


def test_quantity_conversion() -> None:
    a = "The maximum duration of the recovery procedure is 300 ms."
    s = "The maximum duration of the recovery procedure is 0.3 s."
    q = ChallengeQuestion("q", s, {})
    n = quantities(q, s, [hit(a)])
    assert n and n.values == ("0.3 s",)
    assert not quantities(q, s, [hit(a), hit(a.replace("300", "500"))])
    assert not quantities(q, s.replace("0.3 s", "3 MHz"), [hit(a)])
    assert not quantities(q, s, [hit(a.replace("300 ms", "300 ms/s"))])
    question = "The maximum duration of the recovery procedure is what amount?"
    m = ChallengeQuestion("q", question, {"A": "0.2 s", "B": "0.3 s", "C": "1 s"})
    assert quantities(m, question, [hit(a)]) == n


def test_column_and_reference() -> None:
    a = "| Parameter | Data type | Mandatory |\n| --- | --- | --- |\n| pageSize | Integer | Yes |"
    s = "Which Data type applies to pageSize?"
    n = column(s, [hit(a)])
    assert n and n.values == ("Integer",)
    assert not column(s, [hit(a), hit(a.replace("Integer", "Long"))])
    assert not column("Which Data type applies to other?", [hit(a)])
    line = '[1] 3GPP TS 23.501: "System architecture for the 5G System".'
    q = 'Which specification is cited for "System architecture for the 5G System"?'
    c = citation_id(q, [hit(line)])
    assert c and c.values == ("TS 23.501",)
    assert not citation_id(q, [hit(line), hit(line.replace("501", "502"))])

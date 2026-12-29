import pytest

from telco.probes import conditions, links


def test_reject_ambiguous_exceptions_and_empty_conditions() -> None:
    sentence = "The UE shall transmit the requested data, unless the peer cancels the request."
    items = conditions("22.096", "source", sentence)
    assert {q.answer for q in items} == {"TRUE", "FALSE"}
    assert all(q.fact.evidence == sentence and "cancels" in q.question for q in items)
    with pytest.raises(ValueError):
        conditions("22.096", "source", sentence + " " + sentence)
    with pytest.raises(ValueError):
        conditions("22.096", "source", sentence.replace("unless", "when"))


def test_verify_both_tables_and_reject_wrong_link_or_duplicate_key() -> None:
    first = "**Table 7.4-1: payload**\n| subtype | values in Table 7.4-2. |"
    second = (
        "**Table 7.4-2: controls**\n| Value | Message Name |\n| 1 | SAME |\n| 2 | YES |\n| 3 |"
        " CANCEL |\n| 4 | DONE |"
    )
    rows = links(first, second)
    assert len(rows) == 8
    assert {r.answer for r in rows if r.options} == set("ABCD")
    assert [r.answer for r in rows if not r.options].count("TRUE") == 2
    for q in rows:
        assert q.fact.evidence in second
        if q.options:
            assert q.options[q.answer] == q.fact.value
    with pytest.raises(ValueError):
        links(first.replace("7.4-2", "7.4-3"), second)
    with pytest.raises(ValueError):
        links(first, second + "\n| 3 | NO |")

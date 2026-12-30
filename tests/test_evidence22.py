from open_telco_rag.types import SearchResult

from telco.evidence22 import augment, numeric, rule, table


def test_table() -> None:
    data = "| Key | Flag |\n| --- | --- |\n| Start | No |\n| Finish | Yes |"
    assert table("In the table, which Flag for Start and Finish?", [data]) == (
        "Flag: Start = No; Finish = Yes"
    )
    assert table("Which Flag for Start?", [data, data.replace("No", "Yes")]) == ""
    assert table("Which Flag for Restart?", [data]) == ""
    assert table("Which Flag for Start?", [data]) == "Flag: Start = No"


def test_numeric() -> None:
    s = "The maximum time for the test signal is 250 ms."
    assert numeric("The maximum time for the test signal is 0.1 s.", [s]) == s
    assert not numeric(s, [s, s.replace("250", "200")])
    assert not numeric("What is the time?", [s])


def test_rule() -> None:
    s = "Unless the request is valid, the AMF shall not forward the test message."
    assert (
        rule("Unless the request is valid, which node shall not forward the test message?", [s])
        == s
    )
    assert not rule("If the request is valid, which node shall forward the test message?", [s])
    assert not rule(s, [s, s.replace("AMF", "UE")])


def test_deduplication() -> None:
    a = SearchResult("first", 0.0, {}, "Rel-19/a")
    b = SearchResult("second", 0.0, {}, "Rel-19/b")
    assert augment([a], [a, b, b]) == [a, b]

from open_telco_rag.types import SearchResult

from telco.evidence16 import canonical, excerpt, query, resolve
from telco.language14 import parse


def hit(s: str) -> SearchResult:
    return SearchResult(s, 0, {}, "Rel-19/file::1")


def test_release_specific_query() -> None:
    q = "Is TS 23.110 applicable? (according to 3GPP Rel-19, TS 24.301-2 v19.2.0)"
    clean = query(q)
    assert "v19" not in clean and "23.110" in clean
    assert parse(clean).citation == parse(q).citation
    assert query("No suffix.") == "No suffix."
    assert canonical("transmit a message") == canonical("send a message")
    assert canonical("shall not transmit") != canonical("shall transmit")


def test_table_without_identifier() -> None:
    a = hit("Table 1: Rules\n| Key | Mode |\n|---|---|\n| Release | R |\n| Other | Y |")
    b = hit(a.text.replace("| R |", "| X |"))
    q = "Which Mode is associated with Release?"
    row = resolve(q, [a])
    assert row and row.value == "R" and "Other" not in row.text and "Mode" in row.text
    assert not resolve(q, [a, b])
    assert not resolve("What is the Mode for Other and Release?", [a])
    assert not resolve("What is the Mode for Release in Table 2?", [a])


def test_natural_semantic_match() -> None:
    a = hit("The AMF shall send a release notification to the UE.")
    b = hit("The SMF shall send a release notification to the UE.")
    q = "Who must transmit a release notification to the UE?"
    row = resolve(q, [a])
    assert row and row.value == "AMF"
    assert not resolve(q, [a, b])
    assert not resolve("Who must transmit a release notification to the RAN?", [a])
    assert not resolve("Who must not transmit a release notification to the UE?", [a])
    d = hit("**peer link:** a connection used to transmit data between two peers.")
    term = resolve("What do we call a connection used to send data between two peers?", [d])
    assert term and term.value == "peer link"


def test_excerpt_ambiguity() -> None:
    a = hit("The periodic reporting timer for radio link failure is 15 ms.")
    b = hit(a.text.replace("15 ms", "30 ms"))
    q = "How long is the periodic reporting timer for radio link failure?"
    assert excerpt(q, [a]) == a.text
    assert not excerpt(q, [a, b])
    assert not excerpt("What is the timer?", [a])

from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.source25 import extract, resolve

GRID = "| Field | Rx | Tx |\n|---|---|---|\n| Mode A | 12 | 31 |\n| Mode B | 13 | 44 |"
Q = "In column Rx, what are the entries for Mode B and Mode A respectively?"
OPTIONS = {"A": "12 / 13", "B": "13 / 12", "C": "12 / 12"}


def test_adjacent_entries_keep_query_order_and_must_match_an_option() -> None:
    result = extract(Question("x", Q, OPTIONS), (GRID,))
    assert result and result.role == "table" and result.value == "13 / 12"
    assert result.body == "Rx (Mode B, Mode A): 13 / 12"
    assert not extract(Question("y", Q, {"A": "X", "B": "Y"}), (GRID,))
    assert not extract(Question("y", Q, OPTIONS), (GRID, GRID.replace("12", "15")))
    assert not extract(Question("z", Q, OPTIONS), (GRID.replace("| Mode B", "\n| Mode B"),))


def test_keep_boolean_table_scope_and_do_not_handle_negation_or_relative_options() -> None:
    claim = "The table lists 13 / 12 for Mode B and Mode A respectively under Rx."
    assert extract(Question("x", claim, {}), (GRID,))
    for prefix in ("It is false that ", "It is not the case that ", "Except ", "Not "):
        assert not extract(Question("x", prefix + claim, {}), (GRID,))
    dependent = {**OPTIONS, "D": "Both A and B"}
    assert not extract(Question("x", Q, dependent), (GRID,))


def test_only_unique_complete_quantity_with_units() -> None:
    line = "When active, the timer shall expire after 16 ms."
    q = Question("x", "Which value? " + line.replace("16 ms", "…"), {"A": "16 ms", "B": "6 ms"})
    result = extract(q, (line,))
    assert result and result.value == "16 ms" and result.body == line
    assert not extract(q, (line.replace("active", "idle"),))
    assert not extract(q, (line, line.replace("16 ms", "20 ms")))
    assert not extract(q, (line.replace("16 ms", "16 s"),))


def test_exact_role_preserves_condition_and_restores_subject() -> None:
    line = "If the cell fails, the AMF shall issue the network request."
    stem = "If the cell fails, which node has to issue the network request?"
    q = Question("x", stem, {"A": "UE", "B": "AMF"})
    result = extract(q, (line,))
    assert result and result.role == "actor" and result.value == "AMF"
    assert not extract(q, (line.replace("fails", "recovers"),))
    assert not extract(q, (line, line.replace("AMF", "SMF")))


def test_literal_gloss_cannot_drop_an_exception_or_hide_conflict() -> None:
    definition = "The signalling interface joining two network nodes"
    line = f"**Path:** {definition}."
    q = Question("x", f"Which term means {definition}?", {"A": "Path", "B": "Track"})
    item = extract(q, (line,))
    assert item and item.role == "term" and item.value == "Path"
    assert not extract(q, (line[:-1] + " except in sleep mode.",))
    assert not extract(q, (line, line.replace("Path", "Route")))
    assert not resolve("term", [("a", "1"), ("a", "2")])
    assert not resolve("term", [])

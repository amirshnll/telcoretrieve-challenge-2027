from telco.cells24 import association

GRID = "| Field | Rx | Tx |\n|---|---|---|\n| Mode A | 12 | 31 |\n| Mode B | 13 | 44 |"
QUERY = "In column Rx, what are the entries for Mode B and Mode A respectively?"


def test_ordered_pair_has_explicit_column_and_rows() -> None:
    result = association(QUERY, (GRID, GRID))
    assert result and result.keys == ("Mode B", "Mode A")
    assert result.values == ("13", "12")
    assert result.column == "Rx"
    assert "13 / 12" in result.render()


def test_no_cross_table_join_or_ambiguous_pairs() -> None:
    assert not association(QUERY, (GRID, GRID.replace("12", "17")))
    assert not association(QUERY, (GRID.replace("| Mode B", "\n| Mode B"),))
    assert not association(QUERY.replace("Rx", "Rx or Tx"), (GRID,))
    assert not association(QUERY.replace("Mode A", "Mode AB"), (GRID,))
    assert not association(QUERY, (GRID.replace("13", ""),))
    assert not association(QUERY, (GRID.replace("| Tx |", "| Rx |"),))


def test_keep_signs_decimal_identifiers_and_literal_no() -> None:
    text = GRID.replace("Mode A", "9.2.1").replace("12", "-1.0").replace("13", "No")
    q = QUERY.replace("Mode A", "9.2.1")
    pair = association(q, (text,))
    assert pair and pair.values == ("No", "-1.0")
    assert not association(q.replace("9.2.1", "9.2.1.2"), (text,))

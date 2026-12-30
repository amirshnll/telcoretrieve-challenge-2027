from telco.signals26 import Need, inspect, matches, table_fields


def test_standard_part_and_clause_boundaries() -> None:
    need = Need.parse("See clause 5.2.1 of TS 23.501 (according to 3GPP Rel-19, TS 38.101-1)")
    assert need.citation and need.citation.number == "38.101"
    assert need.citation.part == "-1" and need.anchors == ("5.2.1",)
    assert need.accepts("Rel-19/38_series/38101-1-j00.md::otel-0.6b::2")
    for part in ("", "-10", "-2"):
        assert not need.accepts(f"Rel-19/38_series/38101{part}-j00.md::otel-0.6b::2")
    assert not need.accepts("Rel-18/38_series/38101-1-j00.md::otel-0.6b::2")
    assert matches("5.2.1", "## 5.2.1 Title")
    assert not matches("5.2.1", "5.2.10 or 5.2.1.1")
    assert Need.parse("Table A.2-3 and clause 4.5").anchors == ("a.2-3", "4.5")


def test_match_rows_and_caption_without_crossing_tables() -> None:
    q = "In column Rx, what are the entries for Alpha and Beta respectively?"
    table = "| Name | Rx | Tx |\n|---|---|---|\n| Alpha | 12 | 31 |\n| Beta | 34 | 44 |"
    pairs = table_fields(q, table)
    assert len(pairs) == 2 and {v for _, v in pairs} == {"12", "34"}
    assert not table_fields(q, table.replace("Rx", "RxPower"))
    assert not table_fields(q, table.replace("Tx", "Rx"))
    assert inspect(Need.parse(q), table).rows == 2
    assert inspect(Need.parse(q), table.replace("| Beta", "\n| Beta")).rows == 1


def test_quantity_scope_and_equivalent_units_are_not_polarity_votes() -> None:
    q = Need.parse("When active, the timer shall expire after 20 ms.")
    a = inspect(q, "When active, the timer shall expire after 0.02 s.")
    b = inspect(q, "When active, the timer shall expire after 30 ms.")
    c = inspect(q, "When idle, the timer shall expire after 20 ms.")
    assert a.facts == inspect(q, q.stem).facts
    assert a.facts and b.facts and not c.facts
    assert a.facts != b.facts and a.numeric == b.numeric
    assert not inspect(q, "When active, the timer shall expire after 20 bits.").facts


def test_question_gap_and_heading_support() -> None:
    q = Need.parse("Which value? The timer shall expire after … when active.")
    assert inspect(q, "The timer shall expire after 30 ms when active.").numeric
    section = Need.parse("What is in clause 4.1?")
    assert inspect(section, "## 4.1 Title").anchors == 1
    assert inspect(section, "## 4.10 Title").anchors == 0
    assert inspect(section, "## 4.1 Title").heading
    assert not inspect(section, "See clause 4.1 for details.").heading

from open_telco_rag.types import SearchResult

from telco.rowmatch import canonical, resolve


def docs(text: str) -> list[SearchResult]:
    return [SearchResult(text, 0, {}, "Rel-19/file::0")]


def test_numeric_row_retain_header_not_another_table() -> None:
    src = (
        "**Table A.1: Samples**\n| Rate | Compensation |\n| --- | --- |\n| 16 kHz | 37 |\n| 32 kHz"
        " | 74 |\n**Table A.10: Samples**\n| Rate | Compensation |\n| --- | --- |\n| 32 kHz | 123 |"
    )
    row = resolve("How many compensation samples at 32000 Hz in Table A.1?", docs(src))
    assert "74" in row and "123" not in row and "37" not in row and "Compensation" in row
    assert not resolve("At 8 kHz in Table A.1?", docs(src))


def test_col_match_and_normalization() -> None:
    assert canonical("s12 – s20") == canonical("S12-s20")
    assert canonical("0.12") != canonical("012")
    src = (
        "**Table 2.1: Messages**\n| Name | Subclause |\n| --- | --- |\n| FACILITY | 2.3 |\n|"
        " FACILITY REJECT | 2.4 |"
    )
    content = resolve("Where does Table 2.1 list the FACILITY message?", docs(src))
    assert "2.3" in content and "2.4" not in content
    assert not resolve("Find the FACILITY message in Table 2.10.", docs(src))


def test_conflicting_rows_and_false_assertion() -> None:
    src = (
        "**Table 3: Codes**\n| Service | Coding |\n|---|---|\n| Outer loop | 0000 0001 |\n| Inner"
        " loop | 0000 0010 |"
    )
    q = "In Table 3 the code for Outer loop is 0000 0010."
    assert "0000 0001" in resolve(q, docs(src)) and "Inner loop" not in resolve(q, docs(src))
    assert not resolve(q, docs(src + "\n| Outer loop | 0000 0101 |"))
    assert not resolve(q, docs(src), 3)
    assert not resolve("An unrelated question", docs(src))


def test_repeated_key_and_unit_range() -> None:
    src = "Table 4-2: Timing\n| Start | Value |\n| --- | --- |\n| x1 – x3 | 2 |\n| x4 – x5 | 5 |"
    assert "x1" in resolve('What is "x1-x3" in Table 4-2?', docs(src))
    assert not resolve('What is "x1" in Table 4-2?', docs(src))


def test_column_can_precede_the_key() -> None:
    src = "Table 1: Schedules\n| Id | Time |\n|---|---|\n| 0 1 | 1 ms |\n| 0 2 | 2 ms |"
    assert "1 ms" in resolve('Which entry under "Time" corresponds to "0 1" in Table 1?', docs(src))
    assert "2 ms" not in resolve('In Table 1, "0 1" maps to "0 2" in the Time column.', docs(src))

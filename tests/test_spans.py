from telco.spans import cells, near, parse


def test_captions_headers_partial_chunks_and_embedded_pipes() -> None:
    text = (
        "**Table 2.4-1: Traffic**\n| Name | Type | Notes |\n|:--|--:|---|\n| dlVolume | Int | a\\|b"
        " |\n| ulVolume | Float | other |\n\nNext paragraph."
    )
    parts = list(parse(text))
    assert len(parts) == 3
    assert parts[0].caption == "**Table 2.4-1: Traffic**"
    assert parts[1].header == "| Name | Type | Notes |"
    assert cells(parts[0].body) == ("dlVolume", "Int", "a\\|b")
    assert parts[2].body == "Next paragraph." and parts[2].header == ""
    fragment = list(parse("| firstKey | Int |\n| secondKey | Float |"))
    assert [r.body for r in fragment] == ["| firstKey | Int |", "| secondKey | Float |"]
    assert not fragment[1].header


def test_known_header_without_divider_and_mismatched_columns() -> None:
    parts = list(
        parse("| Attribute name | Data type | Cardinality |\n| fooId | Int | 1 |\n| other | X |")
    )
    assert parts[0].header.startswith("| Attribute")
    assert not parts[1].header


def test_preserve_clause_and_numbers_and_list_scope() -> None:
    parts = list(
        parse(
            "### 4.2.1 Access\nIf active, the UE shall:\n- wait for 2.5 ms.\n- check the RRC"
            " state.\nThe node follows TS 23.501. Other text."
        )
    )
    assert len(parts) == 4
    assert "If active" in parts[0].caption and "4.2.1" in parts[1].caption
    assert "2.5 ms" in parts[0].body
    assert parts[2].body.endswith("23.501.") and "If active" not in parts[2].caption


def test_overlap_retains_contradictions_and_case_sensitive_values() -> None:
    text = "The serving UE shall request an update every 10 ms."
    assert near(text, text.replace("UE", "UE  "))
    assert near(text, "- " + text)
    assert near(text, text + " [7]")
    for different in ("shall not", "may"):
        assert not near(text, text.replace("shall", different))
    for value in ("-10 ms", "10 Ms", "100 ms", "10 s"):
        assert not near(text, text.replace("10 ms", value))
    assert not near("| ulData | 1 |", "| dlData | 1 |")

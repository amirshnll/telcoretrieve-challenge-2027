from collections import Counter

from telco.blind import allocation, numeric_facts


def test_full_balance() -> None:
    for size in (80, 200):
        labels = allocation(size)
        assert [len(row) for row in labels] == [size // 4] * 4
        all_keys = Counter(x for row in labels for x in row)
        assert all_keys["TRUE"] == all_keys["FALSE"] == size // 4
        assert all(all_keys[x] == size // 8 for x in "ABCD")


def test_numeric_source_with_qualifier() -> None:
    text = "When the call starts, the maximum permitted delay shall be 12 ms for this mode."
    valid = text.replace("this mode", "reliable traffic")
    assert next(iter(numeric_facts("doc", "12.345", "TS", valid))).stem.startswith("When")
    assert not list(numeric_facts("doc", "12.345", "TS", text))
    assert not list(numeric_facts("doc", "12.345", "TS", valid.replace("12 ms", "12 ms to 20 ms")))
    assert not list(numeric_facts("doc", "12.345", "TS", valid.replace("12 ms", "-12 ms")))


def test_table_later_column() -> None:
    from telco.blind import rows

    text = (
        "**Table 2: Codes**\n| Key | Mode | Value |\n|---|---|---|\n| AA | X | 1 |\n| BB | X | 2"
        " |\n| CC | X | 3 |\n| DD | X | 4 |"
    )
    assert len(list(rows("a", "12.345", "TS", text))) == 4

from telco.ambiguity import alternatives, warnings
from telco.synthesis import Fact


def test_units_same_value_or_conflicting_amount() -> None:
    f = Fact(
        "doc",
        "12.345",
        "quantity",
        "The duration shall be ____.",
        "2 ms",
        "The duration shall be 2 ms.",
    )
    row = "The duration shall be 2 ms.\nThe duration shall be 2000 us."
    assert not warnings(f, alternatives(f, row))
    assert "competing" in warnings(f, alternatives(f, row + "\nThe duration shall be 5 ms."))
    assert "missing" in warnings(f, set())


def test_caption_and_row_disambiguate() -> None:
    f = Fact(
        "doc", "12.345", "field", 'Table 4.1: Data, Key "ABC", column "Size"', "40", "| ABC | 40 |"
    )
    text = "**Table 4.1: Data**\n| Key | Size |\n| --- | --- |\n| ABC | 40 |\n| ABC2 | 10 |"
    assert alternatives(f, text) == {"40"}
    assert alternatives(f, text.replace("4.1", "4.11")) == set()
    assert "competing" in warnings(f, alternatives(f, text + "\n| ABC | 44 |"))


def test_same_action_multiple_actors() -> None:
    f = Fact("doc", "12.345", "actor", "send data", "UE", "The UE shall send data.")
    assert "competing" in warnings(f, alternatives(f, f.evidence + " The BS shall send data."))


def test_decimal_comma_is_not_a_separate_amount() -> None:
    from telco.ambiguity import reject

    f = Fact(
        "doc",
        "12.345",
        "quantity",
        "Elapsed time was 12,____.",
        "5 minutes",
        "Elapsed time was 12,5 minutes.",
    )
    assert "decimal_fragment" in warnings(f, set())
    assert reject(f)
    normal = Fact(
        "doc",
        "12.345",
        "quantity",
        "Elapsed time was ____.",
        "5 minutes",
        "Elapsed time was 5 minutes.",
    )
    assert not reject(normal)

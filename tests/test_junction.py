import pytest

from telco.junction import Source, alternatives, pair
from telco.synthesis import Fact


def test_disjoint_references_and_truth() -> None:
    a = Source(
        Fact(
            "a", "23.123", "field", 'Table 1, key "Owner", column "Size"', "low", "| Owner | low |"
        ),
        "1",
        "high",
    )
    b = Source(
        Fact(
            "b",
            "23.123",
            "field",
            'Table 2, key "Client", column "Size"',
            "fast",
            "| Client | fast |",
        ),
        "2",
        "slow",
    )
    for mode in range(4):
        item = pair(a, b, mode)
        assert item.answer == ("TRUE" if mode in (0, 3) else "FALSE")
        assert "Table 1" in item.question and "Table 2" in item.question
        assert ("slow" in item.question) == (mode == 1)
    with pytest.raises(ValueError):
        pair(a, a, 0)
    with pytest.raises(ValueError):
        pair(a, Source(b.fact, "1", "slow"), 0)


def test_clause_metadata_and_nonambiguous_alternatives() -> None:
    x = alternatives(
        "x",
        "22.100",
        "TS",
        "## 5.4.2 Processing\nThe UE shall transmit the requested data on the uplink.",
    )
    assert len(x) == 1 and x[0].number == "5.4.2" and x[0].other != "shall"
    assert not alternatives(
        "x", "22.100", "TS", "The UE shall transmit the requested data on the uplink."
    )

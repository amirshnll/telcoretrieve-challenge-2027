import pytest
from open_telco_rag.types import SearchResult

from telco.isolate11 import Fixed, query, structure


def test_retrieve_quotation_without_claim() -> None:
    x = (
        'It is not true that "may" does not fit "The UE ____ transmit to the network." (According'
        " to 3GPP TS 22.100)"
    )
    assert query(x) == "The UE ____ transmit to the network."
    with pytest.raises(ValueError):
        query("No citation")
    with pytest.raises(ValueError):
        query('Which "word" is it? (According to 3GPP TS 22.100)')


def test_separate_recorded_experiments_use_same_hits() -> None:
    hit = SearchResult("row", 0, {}, "source")
    fixed = Fixed({"abc": [hit]})
    assert fixed("abc") == [hit]
    with pytest.raises(ValueError):
        fixed("def")
    assert set(structure()) == {"9", "10", "11", "supplement"}

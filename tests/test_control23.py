import pytest

from telco.control23 import plans


def test_retrieve_each_wording_independently() -> None:
    for label in ("fresh", "alternate"):
        first, second = plans(label)
        assert not first.old and first.bank == second.bank == "p23bank/" + label
        assert second.old == first.name and first.name != second.name
    with pytest.raises(ValueError):
        plans("official")

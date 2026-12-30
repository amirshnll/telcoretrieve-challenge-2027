import pytest

from telco.bank21 import check_transfer


def test_mix() -> None:
    kinds = ["reference", "field", "actor", "definition", "field"] * 40
    sizes = [0] * 100 + [3] * 20 + [4] * 50 + [5] * 30
    truth = ["TRUE", "FALSE"] * 50
    check_transfer(kinds, sizes, truth)
    with pytest.raises(ValueError):
        check_transfer(kinds[:-1], sizes, truth)
    with pytest.raises(ValueError):
        check_transfer(kinds, sizes[::-1][1:], truth)
    with pytest.raises(ValueError):
        check_transfer(kinds, sizes, ["FALSE"] * 100)

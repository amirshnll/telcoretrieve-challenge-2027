import pytest

from telco.run24 import HISTORY, NAMES, panels


def test_do_not_mix_new_rewrites_with_previous_ones() -> None:
    assert panels("rewrite")[0] == "p24bank/rewrite"
    assert panels("legacy")[0] == "p21bank/rewrite"
    for key in ("original", "rewrite", *HISTORY):
        _, folders = panels(key)
        assert tuple(folders) == NAMES
        assert len(set(folders.values())) == 6
        assert folders["24"].name == "p24" + key
    with pytest.raises(ValueError):
        panels("official")


def test_all_evaluations_read_the_final_lock() -> None:
    from telco import adaptive24, order24, report24, run24

    for module in (run24, report24, order24):
        assert vars(module)["locked"] is adaptive24.locked

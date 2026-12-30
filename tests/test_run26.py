import pytest

from telco.run26 import HISTORY, NAMES, panels


def test_do_not_mix_new_rewrites_with_previous_ones() -> None:
    assert panels("rewrite")[0] == "p26bank/rewrite"
    assert panels("previous_original")[0] == "p25bank/original"
    assert panels("previous_rewrite")[0] == "p25bank/rewrite"
    assert len(HISTORY) == 2
    for key in ("original", "rewrite", *HISTORY):
        _, folders = panels(key)
        assert tuple(folders) == NAMES
        assert len(set(folders.values())) == 8
        assert folders["26"].name == "p26" + key
    with pytest.raises(ValueError):
        panels("official")


def test_previous_panel_reuses_all_seven_controls() -> None:
    paths = panels("previous_original")[1]
    assert paths["25"].name == "p25original"
    assert paths["23"].name == "p25original23"
    assert panels("original")[1]["25"].name == "p26original25"

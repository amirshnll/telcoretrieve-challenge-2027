import pytest

from telco.run27 import HISTORY, NAMES, panels


def test_do_not_mix_new_rewrites_with_previous_ones() -> None:
    assert panels("rewrite")[0] == "p27bank/rewrite"
    assert panels("previous_original")[0] == "p26bank/original"
    assert panels("previous_rewrite")[0] == "p26bank/rewrite"
    assert len(HISTORY) == 4
    for key in ("original", "rewrite", *HISTORY):
        _, folders = panels(key)
        assert tuple(folders) == NAMES
        assert len(set(folders.values())) == 9
        assert folders["27"].name == "p27" + key
    with pytest.raises(ValueError):
        panels("official")


def test_previous_panel_reuses_all_eight_controls() -> None:
    paths = panels("previous_original")[1]
    assert paths["25"].name == "p26original25"
    assert paths["23"].name == "p26original23"
    assert panels("original")[1]["25"].name == "p27original25"


def test_older_panel_maps_to_original_bank_and_both_retrieval_traces() -> None:
    bank, paths = panels("older_rewrite")
    assert bank == "p25bank/rewrite"
    assert paths["25"].name == "p25rewrite"
    assert paths["26"].name == "p26previous_rewrite"
    assert paths["27"].name == "p27older_rewrite"

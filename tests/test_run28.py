import pytest

from telco.run28 import HISTORY, NAMES, panels


def test_do_not_mix_new_rewrites_with_previous_ones() -> None:
    assert panels("rewrite")[0] == "p28bank/rewrite"
    assert panels("previous_original")[0] == "p27bank/original"
    assert panels("previous_rewrite")[0] == "p27bank/rewrite"
    assert len(HISTORY) == 6
    for key in ("original", "rewrite", *HISTORY):
        _, folders = panels(key)
        assert tuple(folders) == NAMES
        assert len(set(folders.values())) == 10
        assert folders["28"].name == "p28" + key
    with pytest.raises(ValueError):
        panels("official")


def test_previous_panel_reuses_all_nine_controls() -> None:
    paths = panels("previous_original")[1]
    assert paths["25"].name == "p27original25"
    assert paths["23"].name == "p27original23"
    assert panels("original")[1]["25"].name == "p28original25"


def test_history_is_matched_against_each_prior_bank() -> None:
    for stage, name in enumerate(("earliest_", "older_", "previous_", ""), 25):
        bank, paths = panels(name + "rewrite")
        assert bank == f"p{stage}bank/rewrite"
        assert paths["27"].name == (
            "p28rewrite27"
            if stage == 28
            else "p27" + ("older_", "previous_", "")[stage - 25] + "rewrite"
        )
    assert panels("earliest_original")[1]["25"].name == "p25original"

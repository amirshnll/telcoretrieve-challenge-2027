import pytest

from telco.run25 import HISTORY, NAMES, panels


def test_do_not_mix_new_rewrites_with_previous_ones() -> None:
    assert panels("rewrite")[0] == "p25bank/rewrite"
    assert panels("legacy")[0] == "p21bank/rewrite"
    assert panels("previous_original")[0] == "p24bank/original"
    assert panels("previous_rewrite")[0] == "p24bank/rewrite"
    assert len(HISTORY) == 11
    for key in ("original", "rewrite", *HISTORY):
        _, folders = panels(key)
        assert tuple(folders) == NAMES
        assert len(set(folders.values())) == 7
        assert folders["25"].name == "p25" + key
    with pytest.raises(ValueError):
        panels("official")


def test_replay_uses_23_as_the_parent() -> None:
    from telco.run25 import parent

    assert parent("original") == "p25original23"
    assert parent("previous_rewrite") == "p24rewrite23"
    assert parent("blind") == "p23blind"

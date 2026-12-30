import pytest

from telco.challenge28 import inputs, names, variant
from telco.runner import DATA
from telco.trial21 import ROOT


def test_replay_each_bank_only_from_its_own_parent() -> None:
    assert inputs("official") == (DATA / "Test.csv", "p28official")
    assert inputs("repeat") == (DATA / "Test.csv", "p28repeat")
    assert inputs("reverse") == (ROOT / "p21reverse.csv", "p28reverse")
    assert inputs("earliest_original") == (ROOT / "p25bank/original", "p27older_original")
    assert inputs("rewrite") == (ROOT / "p28bank/rewrite", "p28rewrite27")
    with pytest.raises(ValueError):
        inputs("other")


def test_supplement_does_not_replace_primary_outputs() -> None:
    assert variant("target") == "target"
    assert variant("base") == "structured"
    with pytest.raises(ValueError):
        variant("other")
    assert len(names()) == 11 and len(set(names())) == 11
    for key in names():
        assert not inputs(key)[1].startswith("p28s")

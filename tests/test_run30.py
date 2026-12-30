import pytest

from telco.run30 import HISTORY, NAMES, panels


def test_new_bank_uses_all_twelve_independent_controls() -> None:
    assert NAMES == (
        "18a",
        "20c",
        "21",
        "22",
        "23",
        "24",
        "25",
        "26",
        "27",
        "28",
        "28s",
        "29",
        "30",
    )
    assert len(HISTORY) == 10
    for key in ("original", "rewrite", *HISTORY):
        _, folders = panels(key)
        assert tuple(folders) == NAMES and len(set(folders.values())) == 13
        assert folders["30"].name == "p30" + key
    for key in ("official", "bank24_rewrite", "bank25_invalid"):
        with pytest.raises(ValueError):
            panels(key)


def test_paired_parent_selection_is_exact() -> None:
    for stage, prefix in enumerate(("earliest_", "older_", "previous_", ""), 25):
        key = f"bank{stage}_rewrite"
        bank, folders = panels(key)
        assert bank == f"p{stage}bank/rewrite"
        assert folders["28s"].name == "p28s" + prefix + "rewrite"
        assert folders["28"].name == "p28" + prefix + "rewrite"
    assert panels("original")[1]["28s"].name == "p30original28s"
    assert panels("bank25_original")[1]["25"].name == "p25original"

    assert panels("bank29_original")[1]["29"].name == "p29original"
    assert panels("bank25_rewrite")[1]["29"].name == "p29bank25_rewrite"
    assert panels("original")[1]["29"].name == "p30original29"

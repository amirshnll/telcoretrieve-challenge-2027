from dataclasses import replace

import pytest

from telco.validation import Result
from telco.verify14 import adjust, compare_six, panel_names, stability, validate_log


def test_paired_statistics() -> None:
    row = Result("1", "23", "actor", "tf", "TRUE", "TRUE", 100, 1, 1, True, "correct")
    wrong = replace(row, answer="FALSE", outcome="generator")
    panel = {str(p): [wrong] for p in range(9, 15)}
    panel["14"] = [row]
    assert compare_six(panel)["13"]["gained"] == 1
    assert stability([row], [wrong])["changed"] == 1
    with pytest.raises(ValueError):
        stability([row], [replace(row, key="2")])
    with pytest.raises(ValueError):
        compare_six({"9": [row]})
    assert adjust([0.001, 0.01, 0.02, 0.1, 0.7]) == pytest.approx([0.005, 0.04, 0.06, 0.2, 0.7])
    with pytest.raises(ValueError):
        adjust([0.1])


def test_log_guard() -> None:
    validate_log(["a"], ["a"], [1], [1])
    with pytest.raises(ValueError):
        validate_log(["a"], ["b"], [1], [1])
    with pytest.raises(ValueError):
        validate_log(["a"], ["a"], [1], [2])
    assert panel_names("primary")[0] == "p14blind"
    assert panel_names("prev13")[-1] == "p14prev13"
    assert len(panel_names("official")) == 7
    with pytest.raises(ValueError):
        panel_names("bad")

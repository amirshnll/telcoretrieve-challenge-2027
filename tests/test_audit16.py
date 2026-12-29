from dataclasses import replace

import pytest

from telco.audit16 import check_stems, stability
from telco.validation import Result


def test_correct_pairs() -> None:
    x = Result("1", "23", "actor", "tf", "TRUE", "TRUE", 100, 1, 1, True, "correct")
    y = replace(x, key="2", answer="FALSE")
    r = stability([x, y], [x, replace(y, answer="TRUE")])
    assert r["both_correct"] == 1 and r["changed"] == 1 and r["tf_both"] == 1
    with pytest.raises(ValueError):
        stability([x], [replace(x, truth="FALSE")])
    with pytest.raises(ValueError):
        stability([x], [y])
    with pytest.raises(ValueError):
        stability([], [])


def test_ignore_case_and_spacing() -> None:
    assert check_stems(["What time?"], ["At what time?"], ["Which node?"]) == 2
    with pytest.raises(ValueError):
        check_stems(["What time?"], ["How?"], [" wHAT   time?"])
    with pytest.raises(ValueError):
        check_stems(["How?"], ["how?"], ["What?"])

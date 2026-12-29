from dataclasses import replace

import pytest

from telco.development_gate import Trial, require
from telco.validation import Result, compare


def test_reject_regressions_and_partial_runs() -> None:
    base = Result("1", "22.100", "definition", "tf", "TRUE", "TRUE", 108, 1, 1, True, "correct")
    good = compare([base], [replace(base, tokens=99)])
    require(Trial("bank", "first", "second", 1), good)
    for result in (replace(good, accuracy_pp=-1), replace(good, new=replace(good.new, score=0))):
        with pytest.raises(ValueError):
            require(Trial("bank", "first", "second", 1), result)
    with pytest.raises(ValueError):
        require(Trial("bank", "first", "second", 2), good)

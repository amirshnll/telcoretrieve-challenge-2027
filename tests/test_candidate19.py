from pathlib import Path

import pytest

from telco.candidate19 import Candidate, verify_choice
from telco.reserve19 import Balanced
from telco.runner15 import Run
from telco.runner19 import experiments


def test_strategy() -> None:
    c = Candidate(Path("x"), Balanced("span"))
    assert c.reference(Run("b", "a", "b19legacy", "span")) == "p18ref17s"
    assert c.reference(Run("b", "a18prev9", "b19prev9", "span")) == "p17controlprev9"
    assert c.reference(experiments("alt", "span")[0]) == "p19/p18alt17s"
    with pytest.raises(ValueError):
        c.reference(Run("b", "a", "b19unknown", "span"))


def test_choice() -> None:
    data = {
        "span": {"public_tokens": 9860, "dev_clip": 30},
        "careful": {"public_tokens": 10010, "dev_clip": 1},
    }
    assert verify_choice("span", data) == "span"
    with pytest.raises(ValueError):
        verify_choice("careful", data)

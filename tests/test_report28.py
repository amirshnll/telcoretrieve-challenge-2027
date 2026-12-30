from dataclasses import replace

import pytest

from telco.report28 import outcome
from telco.validation import Result


def test_route_accounting_separates_harm_and_gain() -> None:
    a = Result("q", "s", "rule", "tf", "TRUE", "TRUE", 89, 1, 1, True, "correct")
    b = replace(a, answer="FALSE", tokens=82)
    assert outcome(a, b) == ("lost", 7)
    assert outcome(b, a) == ("gained", -7)
    assert outcome(a, a) == ("held", 0)
    assert outcome(b, b) == ("missed", 0)
    with pytest.raises(ValueError):
        outcome(a, replace(a, truth="FALSE"))


def test_locked_policy() -> None:
    from telco import order28, report28, run28, trial28

    for module in (order28, report28, run28):
        assert vars(module)["locked"] is trial28.locked

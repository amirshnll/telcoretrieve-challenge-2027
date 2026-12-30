from dataclasses import replace

import pytest

from telco.report27 import effect
from telco.validation import Result


def test_measure_each_component_and_interaction() -> None:
    a = Result("q", "s", "rule", "tf", "TRUE", "TRUE", 89, 1, 1, True, "correct")
    b = replace(a, answer="FALSE")
    assert effect([b], [a], [a], [a]) == {
        "retrieval": 1,
        "prompt": 1,
        "joint": 1,
        "interaction": -1,
    }
    with pytest.raises(ValueError):
        effect([a], [b], [a], [replace(a, truth="FALSE")])


def test_locked_policy() -> None:
    from telco import order27, report27, run27, trial27

    for module in (order27, report27, run27):
        assert vars(module)["locked"] is trial27.locked

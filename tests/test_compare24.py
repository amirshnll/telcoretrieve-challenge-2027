from dataclasses import replace

import pytest

from telco.compare24 import Gate, bindings, paired_stats
from telco.validation import Result


def test_strict_targets() -> None:
    g = Gate(True, 185, 185, 18999, 18999, (0,) * 10, 0)
    assert g.passed()
    for change in (
        replace(g, original=184),
        replace(g, rewrite=184),
        replace(g, second=19000),
        replace(g, prior=(0,) * 9 + (-1,)),
        replace(g, both=-1),
        replace(g, official=False),
    ):
        assert not change.passed()


def test_same_number_does_not_prove_correct_binding() -> None:
    keys = ("Alpha", "Beta")
    values = ("10", "20")
    assert bindings("Rx (Alpha, Beta): 10 / 20", "Rx", keys, values)
    assert bindings("Rx: Alpha = 10; Beta = 20", "Rx", keys, values)
    assert not bindings("Rx: Alpha = 20; Beta = 10", "Rx", keys, values)
    assert not bindings("Rx: Alpha = 10; Beta = 201", "Rx", keys, values)
    assert not bindings("Tx (Alpha, Beta): 10 / 20", "Rx", keys, values)


def test_paired_statistics_hold_labels_fixed() -> None:
    x = Result("q", "r", "x", "tf", "TRUE", "TRUE", 1, 0, 0, False, "correct")
    y = replace(x, answer="FALSE")
    assert paired_stats([x], [y], [x], [x])["gained"] == 1
    with pytest.raises(ValueError):
        paired_stats([x], [replace(x, truth="FALSE")], [y], [x])

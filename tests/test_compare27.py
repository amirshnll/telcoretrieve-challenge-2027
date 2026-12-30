from dataclasses import replace

import pytest

from telco.compare27 import Gate, analyze, pairs
from telco.run27 import NAMES
from telco.validation import Result


def test_strict_release_includes_the_boolean_and_history_requirements() -> None:
    g = Gate(True, (185, 185), (93, 93), (0, 0), (0, 0), 0, (0,) * 4, (0, 0))
    assert g.passed()
    for change in (
        replace(g, original_and_rewrite=(184, 190)),
        replace(g, tf=(93, 92)),
        replace(g, mc_delta=(-1, 2)),
        replace(g, tf_delta=(2, -1)),
        replace(g, both_delta=-1),
        replace(g, previous=(1,) * 3),
        replace(g, previous=(-1,) * 4),
        replace(g, evidence=(-1, 0)),
        replace(g, official=False),
    ):
        assert not change.passed()


def test_pair_comparison_and_automatic_failure_on_label_drift() -> None:
    x = Result("q", "r", "x", "tf", "TRUE", "TRUE", 1, 0, 0, False, "correct")
    y = replace(x, answer="FALSE", outcome="generator")
    panel = {k: [x if k == "27" else y] for k in NAMES}
    assert set(NAMES) <= set(analyze(panel))
    assert set(pairs(panel, panel)) == set(NAMES)
    changed = {**panel, "27": [replace(x, truth="FALSE")]}
    with pytest.raises(ValueError):
        pairs(panel, changed)
    with pytest.raises(ValueError):
        analyze(changed)


def test_missing_control_fails() -> None:
    with pytest.raises(ValueError):
        analyze({})

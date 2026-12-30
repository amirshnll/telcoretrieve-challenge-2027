from dataclasses import replace

import pytest

from telco.compare30 import Gate, analyze, pairs
from telco.run30 import NAMES
from telco.validation import Result


def test_strict_release_includes_the_boolean_and_history_requirements() -> None:
    g = Gate(True, (185, 185), (93, 93), (0, 0), (0, 0), 0, (0,) * 10, (0, 0), (0, 0, 0, 0))
    assert g.passed()
    for change in (
        replace(g, original_and_rewrite=(184, 190)),
        replace(g, tf=(93, 92)),
        replace(g, mc_delta=(-1, 2)),
        replace(g, tf_delta=(2, -1)),
        replace(g, both_delta=-1),
        replace(g, previous=(1,) * 3),
        replace(g, previous=(-1,) * 10),
        replace(g, evidence=(-1, 0)),
        replace(g, official=False),
        replace(g, polarity=(-1, 1, 1, 1)),
    ):
        assert not change.passed()


def test_pair_comparison_and_automatic_failure_on_label_drift() -> None:
    x = Result("q", "r", "x", "tf", "TRUE", "TRUE", 1, 0, 0, False, "correct")
    y = replace(x, answer="FALSE", outcome="generator")
    panel = {k: [x if k == "30" else y] for k in NAMES}
    assert set(NAMES) <= set(analyze(panel))
    assert set(pairs(panel, panel)) == set(NAMES)
    changed = {**panel, "30": [replace(x, truth="FALSE")]}
    with pytest.raises(ValueError):
        pairs(panel, changed)
    with pytest.raises(ValueError):
        analyze(changed)


def test_missing_control_fails() -> None:
    with pytest.raises(ValueError):
        analyze({})


def test_count_both_false_acceptance_and_false_rejection() -> None:
    from telco.compare30 import confusion

    x = Result("q", "r", "t", "tf", "TRUE", "TRUE", 89, 0, 0, False, "correct")
    y = replace(x, key="2", truth="FALSE")
    z = replace(x, key="3", answer="FALSE")
    assert confusion([x, y, z]) == {"tp": 1, "fp": 1, "fn": 1, "tn": 0}
    assert confusion([replace(x, kind="mc")]) == {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    with pytest.raises(ValueError):
        confusion([replace(x, answer="ambiguous")])


def test_count_recovered_true_claims_without_hiding_new_misses() -> None:
    from telco.compare30 import repairs

    a = Result("1", "r", "t", "tf", "TRUE", "TRUE", 89, 0, 0, False, "correct")
    b = replace(a, key="2")
    x = replace(a, answer="FALSE")
    y = replace(b, answer="FALSE")
    assert repairs([a, b], [x, b], [a, y]) == {"missed": 1, "fixed": 1, "new": 1, "remaining": 0}
    with pytest.raises(ValueError):
        repairs([a], [x], [y])

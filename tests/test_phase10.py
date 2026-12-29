from dataclasses import replace
from pathlib import Path

import pytest

from telco.phase10 import check_prefix, decide, figure, pooled
from telco.reconcile import Snapshot
from telco.validation import Result, compare


def test_independent_gate_rejects_a_pooled_win_with_a_local_regression() -> None:
    one = Result("1", "11.000", "field", "mc", "B", "B", 125, 1, 1, True, "correct")
    good = compare([one], [replace(one, tokens=119)])
    bad = compare([one], [replace(one, answer="C", tokens=119)])
    assert decide([good] * 5, good, 119)
    assert not decide([good] * 4 + [bad], good, 119)
    assert not decide([good] * 5, bad, 119)
    assert not decide([good] * 5, good, 121)
    with pytest.raises(ValueError):
        decide([], good, 115)
    assert len({x.key for x in pooled({"x": [one], "y": [one]})}) == 2


def test_support_prefix_checks_both_text_and_ids() -> None:
    old = Snapshot("q", ["1", "2"], ["one", "two"], "a", "A")
    assert check_prefix(old, replace(old, prompt="b"))
    assert not check_prefix(old, replace(old, texts=["other", "two"]))
    assert not check_prefix(old, replace(old, ids=["1"], texts=["one"]))


def test_accuracy_chart(tmp_path: Path) -> None:
    point = Result("q", "12.345", "actor", "mc", "A", "A", 100, 1, 1, True, "correct")
    fig = tmp_path / "figure.png"
    figure({"test": compare([point], [point])}, fig)
    assert fig.stat().st_size > 1000

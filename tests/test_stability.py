from dataclasses import replace

import pytest

from telco.stability import score_ceiling, summarize
from telco.validation import Result


def test_option_changes_do_not_count_relabelled_answers_twice() -> None:
    mc = Result("1", "11.000", "field", "mc", "B", "B", 100, 1, 1, True, "correct")
    tf = replace(mc, key="2", kind="tf", truth="TRUE", answer="FALSE", outcome="generator")
    data = summarize([mc, tf], [["B", "FALSE"], ["A", "FALSE"], ["B", "FALSE"]], ["B", "FALSE"])
    assert data["order_unstable"] == 1 and data["persistent_errors"] == 1
    assert data["rotated_correct"] == [1, 0, 1] and data["layout_changes"] == 0
    assert data["stable_generator_errors"] == 1
    with pytest.raises(ValueError):
        summarize([mc, tf], [["A"]], ["A", "FALSE"])


def test_ceiling_is_not_claimed_as_real_gain() -> None:
    a = Result("1", "11.000", "field", "mc", "B", "D", 80, 0, 0, False, "retrieval")
    b = replace(a, key="2", family="12.000", support=1, retained=True, outcome="generator")
    ceiling = score_ceiling([a, b])
    assert ceiling["generator"]["count"] == 1 and ceiling["generator"]["max_score_gain"] == 35
    assert ceiling["retrieval"]["count"] == 1
    assert ceiling["compression"]["count"] == 0
    assert ceiling["generator"]["interval95"][1] <= 100
    with pytest.raises(ValueError):
        score_ceiling([])

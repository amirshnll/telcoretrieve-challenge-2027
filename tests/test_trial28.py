from dataclasses import replace

import pytest

from telco.policy28 import MODES
from telco.trial25 import Counts, Score
from telco.trial28 import choose


def test_select_for_paired_accuracy_and_both_formats() -> None:
    scores = [Score(k, Counts(45, 45, 43), Counts(47, 46, 44), 9950, 9400, 9400) for k in MODES]
    assert choose(scores).mode == "base"
    scores[1] = replace(scores[1], tf=Counts(49, 47, 46))
    scores[2] = replace(scores[2], tf=Counts(50, 50, 50), mc=Counts(41, 49, 41))
    scores[3] = replace(scores[3], tf=Counts(50, 50, 50), public=10000)
    assert choose(scores).mode == "terms"
    with pytest.raises(ValueError):
        choose(scores[:-1])
    with pytest.raises(ValueError):
        choose([replace(s, mc=Counts(50, 50, 49)) for s in scores])


def test_experiment_remains_measurable_if_all_exceed_budget() -> None:
    scores = [Score(k, Counts(45, 45, 43), Counts(47, 46, 44), 10012, 9400, 9400) for k in MODES]
    assert choose(scores).mode == "base"


def test_tie_breaks_by_cost_only_after_retaining_each_type() -> None:
    scores = [Score(k, Counts(45, 45, 43), Counts(47, 46, 44), 9950, 9400, 9400) for k in MODES]
    scores[1] = replace(scores[1], public=9600, tf=Counts(46, 47, 45))
    scores[2] = replace(scores[2], public=9750)
    assert choose(scores).mode == "slots"
    with pytest.raises(ValueError):
        choose(scores[::-1])

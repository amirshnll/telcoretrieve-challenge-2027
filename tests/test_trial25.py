from dataclasses import replace

import pytest

from telco.policy25 import MODES
from telco.trial25 import Counts, Score, choose, measure


def trial() -> list[Score]:
    return [Score(k, Counts(43, 42, 40), Counts(46, 45, 43), 9985, 9700, 9600) for k in MODES]


def test_no_trade_of_boolean_quality_or_public_budget_for_choice_accuracy() -> None:
    scores = trial()
    assert choose(scores).mode == "base"
    scores[1] = replace(scores[1], mc=Counts(49, 49, 49), tf=Counts(45, 44, 43))
    scores[2] = replace(scores[2], mc=Counts(48, 47, 46), public=10000)
    scores[3] = replace(scores[3], mc=Counts(44, 44, 43))
    assert choose(scores).mode == "restore"
    with pytest.raises(ValueError):
        choose(scores[:-1])
    with pytest.raises(ValueError):
        choose(scores[:-1] + [scores[1]])


def test_validate_counts_and_pair_overlap() -> None:
    assert measure([True] * 50, [True, False] * 25) == Counts(50, 25, 25)
    with pytest.raises(ValueError):
        measure([False], [True])
    for counts in (Counts(45, 45, 20), Counts(51, 40, 40), Counts(3, 5, 4)):
        scores = trial()
        scores[0] = replace(scores[0], tf=counts)
        with pytest.raises(ValueError):
            choose(scores)

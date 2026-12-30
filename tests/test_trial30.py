from dataclasses import replace

import pytest

from telco.policy30 import MODES
from telco.trial25 import Counts
from telco.trial30 import Score, choose, measure


def trials() -> list[Score]:
    return [
        Score(
            m,
            Counts(47, 46, 46),
            Counts(46, 46, 43),
            Counts(91, 92, 85),
            9928,
            40000,
            Counts(45, 46, 43),
            (23, 23, 23, 23),
        )
        for m in MODES
    ]


def test_gate_rejects_drop_on_one_polarity_or_format() -> None:
    scores = trials()
    assert choose(scores).mode == "base"
    good = replace(scores[1], tf=Counts(47, 47, 45), split=(24, 23, 24, 23), public=9940)
    scores[1] = good
    scores[2] = replace(
        scores[2], tf=Counts(50, 50, 50), split=(25, 25, 25, 25), stress=Counts(90, 95, 89)
    )
    scores[3] = replace(scores[3], tf=Counts(50, 50, 50), split=(25, 25, 25, 25), public=10000)
    assert choose(scores) == good
    with pytest.raises(ValueError):
        choose(scores[:-1])
    with pytest.raises(ValueError):
        choose([replace(s, mc=Counts(46, 46, 45)) if i == 1 else s for i, s in enumerate(scores)])


def test_require_joint_success_before_lower_cost() -> None:
    scores = trials()
    scores[1] = replace(scores[1], stress=Counts(95, 94, 91))
    scores[2] = replace(scores[2], stress=Counts(94, 94, 90), public=9900)
    assert choose(scores) == scores[1]
    with pytest.raises(ValueError):
        choose([replace(s, stress=Counts(99, 99, 97)) for s in scores])


def test_pair_counts_require_full_sample() -> None:
    assert measure([True, False], [True, True], 2) == Counts(1, 2, 1)
    with pytest.raises(ValueError):
        measure([True], [True, False], 2)


def test_no_trade_of_true_claims_for_more_correct_rejections() -> None:
    scores = trials()
    scores[1] = replace(scores[1], tf=Counts(47, 47, 44), split=(22, 25, 24, 23))
    scores[2] = replace(scores[2], actors=Counts(44, 49, 44))
    assert choose(scores).mode == "base"
    scores[3] = replace(scores[3], actors=Counts(48, 48, 47))
    assert choose(scores) == scores[3]
    scores[4] = replace(scores[4], split=(26, 20, 23, 23))
    with pytest.raises(ValueError):
        choose(scores)

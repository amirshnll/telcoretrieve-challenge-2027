from dataclasses import replace

import pytest

from telco.policy27 import MODES
from telco.specialist27 import Specialist, choose
from telco.trial25 import Counts, Score


def test_select_each_format_without_trading_losses_across_formats() -> None:
    scores = [Score(k, Counts(46, 45, 43), Counts(46, 46, 43), 9963, 9800, 9800) for k in MODES]
    scores[6] = replace(scores[6], mc=Counts(43, 42, 40), tf=Counts(47, 47, 45))
    scores[4] = replace(scores[4], tf=Counts(48, 45, 45))
    result = choose(scores)
    assert result == Specialist("fusion", "brief")
    assert result.for_choice(True).mode == "fusion"
    assert result.for_choice(False).mode == "brief"
    with pytest.raises(ValueError):
        choose(scores[:-1])
    with pytest.raises(ValueError):
        choose([replace(s, tf=Counts(49, 50, 45)) for s in scores])


def test_simpler_tied_branches_win_and_noncompliant_costs_fail() -> None:
    scores = [Score(k, Counts(46, 45, 43), Counts(46, 46, 43), 9963, 9900, 9900) for k in MODES]
    assert choose(scores) == Specialist("fusion", "fusion")
    scores[1] = replace(scores[1], tf=Counts(50, 50, 50), public=10001)
    assert choose(scores) == Specialist("fusion", "fusion")

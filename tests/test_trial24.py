from dataclasses import replace

import pytest

from telco.trial24 import Score, choose


def test_strict_public_budget_and_balanced_development() -> None:
    a = Score("plain", 93, 93, 91, 9500, 9000, 9000)
    b = Score("pairs", 92, 91, 88, 9400, 9480, 9300)
    c = Score("focus", 92, 91, 88, 9300, 9300, 9100)
    d = Score("lean", 93, 89, 84, 9100, 9200, 9050)
    assert choose([a, b, c, d], pilot=True) == c
    assert choose([replace(a, total=9499), b, c, d], pilot=True).mode == "plain"
    with pytest.raises(ValueError):
        choose([a, b, c, replace(d, both=94)], pilot=True)
    with pytest.raises(ValueError):
        choose([a, b, b, d], pilot=True)


def test_second_round_requires_full_response_cue_variants() -> None:
    modes = ("full", "prefix", "period", "guard", "limit", "proof")
    trials = [Score(k, 90, 90, 85, 9350, 9070, 9250) for k in modes]
    trials[1] = replace(trials[1], original=93, rewrite=93, both=88)
    assert choose(trials).mode == "prefix"
    with pytest.raises(ValueError):
        choose(trials, pilot=True)

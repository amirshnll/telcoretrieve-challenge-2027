from dataclasses import replace

import pytest

from telco.adaptive24 import MODES, Policy, choose
from telco.trial24 import Score


def test_prefer_accuracy_then_efficiency_at_matching_accuracy() -> None:
    trials = [Score(k, 90, 90, 85, 9400, 9460, 9460) for k in MODES]
    trials[1] = replace(trials[1], original=93, rewrite=93, both=88)
    trials[2] = replace(trials[2], original=98, rewrite=96, both=95, total=9500)
    assert choose(trials) == trials[1]
    with pytest.raises(ValueError):
        choose(trials[:-1])
    with pytest.raises(ValueError):
        Policy("none")

from dataclasses import replace

import pytest

from telco.decision26 import decision, match
from telco.validation import Result


def test_reject_regressions_even_with_higher_accuracy() -> None:
    a = Result("q", "s", "rule", "tf", "TRUE", "TRUE", 89, 1, 1, True, "correct")
    b = replace(a, kind="mc", answer="A", truth="A")
    sample = [a] * 100 + [b] * 100
    assert decision(True, sample, sample, sample, sample, (0, 0)).passed()
    worse = [replace(a, support=0), *sample[1:]]
    assert not decision(True, sample, sample, worse, sample, (0, 0)).passed()
    with pytest.raises(ValueError):
        decision(True, sample, sample, worse[:-1], sample, (0, 0))
    with pytest.raises(ValueError):
        match([a], [replace(a, truth="FALSE")])


def test_paired_score_checks_both_successes() -> None:
    a = Result("q", "s", "rule", "tf", "TRUE", "TRUE", 89, 1, 1, True, "correct")
    b = replace(a, answer="FALSE")
    assert match([a, b, a], [a, a, b]) == 1

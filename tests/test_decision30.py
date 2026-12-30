from dataclasses import replace

import pytest

from telco.decision26 import match
from telco.decision30 import decision
from telco.validation import Result


def test_reject_regressions_even_with_higher_accuracy() -> None:
    a = Result("q", "s", "rule", "tf", "TRUE", "TRUE", 89, 1, 1, True, "correct")
    b = replace(a, kind="mc", answer="A", truth="A")
    sample = [a] * 100 + [b] * 100
    assert decision(True, sample, sample, sample, sample, (0,) * 10).passed()
    worse = [replace(a, support=0), *sample[1:]]
    assert not decision(True, sample, sample, worse, sample, (0,) * 10).passed()
    with pytest.raises(ValueError):
        decision(True, sample, sample, worse[:-1], sample, (0,) * 10)
    with pytest.raises(ValueError):
        match([a], [replace(a, truth="FALSE")])


def test_wrong_history_size_blocks_promotion() -> None:
    a = Result("q", "s", "rule", "tf", "TRUE", "TRUE", 89, 1, 1, True, "correct")
    sample = [a] * 100 + [replace(a, kind="mc")] * 100
    assert not decision(True, sample, sample, sample, sample, (0, 0)).passed()


def test_loss_on_positive_claims_is_not_cancelled_by_negative_gains() -> None:
    yes = Result("q", "s", "rule", "tf", "TRUE", "TRUE", 89, 1, 1, True, "correct")
    no = replace(yes, truth="FALSE", answer="FALSE")
    old = [yes] * 50 + [no] * 49 + [replace(no, answer="TRUE")] + [replace(yes, kind="mc")] * 100
    new = [replace(yes, answer="FALSE")] + [yes] * 49 + [no] * 50 + old[100:]
    g = decision(True, old, old, new, new, (0,) * 10)
    assert g.tf_delta == (0, 0) and min(g.polarity) == -1 and not g.passed()

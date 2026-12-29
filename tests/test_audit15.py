from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion

from telco.audit15 import fit, pair_stats, rotation, scale
from telco.reliability import Record
from telco.validation import Result


def test_option_order_is_semantic() -> None:
    a = ChallengeQuestion("q", "Which node?", {"A": "UE", "B": "AMF", "C": "SMF"})
    b = ChallengeQuestion("v", "Which node?", {"A": "AMF", "B": "SMF", "C": "UE"})
    assert rotation(a, b, "A", "C")
    assert not rotation(a, b, "A", "A")
    with pytest.raises(ValueError):
        rotation(a, a, "B", "B")


def test_changed_truth_requires_changed_answer() -> None:
    yes = Result("1", "23", "actor", "tf", "TRUE", "TRUE", 100, 1, 1, True, "correct")
    no = replace(yes, truth="FALSE", answer="FALSE")
    q = ChallengeQuestion("q", "An assertion.", {})
    assert pair_stats([yes], [no], [q], [q])["both_correct"] == 1
    assert pair_stats([yes], [replace(no, answer="TRUE")], [q], [q])["unchanged_binary"] == 1
    with pytest.raises(ValueError):
        pair_stats([yes], [yes], [q], [q])


def test_scaling_respects_option_count() -> None:
    log = [Record("q", "A", 0.95, 0.8)]
    assert scale(log, [5], 0)[0].probability == 0.2
    assert scale(log, [3], 0)[0].probability == pytest.approx(1 / 3)
    assert fit(log, [False], [3]) == 0
    assert fit(log, [True], [3]) == 1
    with pytest.raises(ValueError):
        scale(log, [1], 0.5)
    with pytest.raises(ValueError):
        scale(log, [4], -1)

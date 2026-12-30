from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.order24 import audit_change, ready
from telco.reconcile import Snapshot


def test_strict_cost_and_prompt_replay() -> None:
    assert ready(9499, 155, 50, True, 2460, 0)
    assert not ready(9500, 155, 50, True, 2460, 0)
    assert not ready(9400, 155, 50, False, 2460, 0)
    assert not ready(9400, 155, 50, True, 2460, 1)


def test_separate_format_and_evidence_effects() -> None:
    q = Question("x", "The delay is 10 ms.", {})
    a = Snapshot("x", ["doc"], ["original"], "10 ms\n\nThe delay is 10 ms.\nTRUE?", "TRUE")
    b = replace(a, prompt=a.prompt.replace("TRUE?", "TRUE/FALSE"))
    assert audit_change(q, a, b) == ("format", False)
    c = replace(b, prompt=b.prompt.replace("10 ms", "Delay 10 ms", 1), answer="FALSE")
    assert audit_change(q, a, c) == ("evidence", True)
    with pytest.raises(ValueError):
        audit_change(q, a, replace(c, ids=["wrong"]))

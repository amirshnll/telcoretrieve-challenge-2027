from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.order26 import check_change, ready
from telco.reconcile import Snapshot


def test_public_gate_requires_all_layouts_and_fewer_than_ten_thousand_tokens() -> None:
    assert ready(9999, 155, 50, True, 2460, 0)
    assert not ready(10000, 155, 50, True, 2460, 0)
    assert not ready(9985, 155, 49, True, 2460, 0)
    assert not ready(9985, 155, 50, True, 2460, 1)


def test_classifies_retrieval_changes_and_rejects_misaligned_rows() -> None:
    q = Question("x", "The delay is 10 ms.", {})
    a = Snapshot("x", ["doc"], ["original"], "10 ms\n\nThe delay is 10 ms.\nTRUE?", "TRUE")
    b = replace(a, prompt="Delay " + a.prompt, answer="FALSE", ids=["other"])
    assert check_change(q, a, b) == ("evidence", True)
    assert check_change(q, a, replace(a, ids=["other"])) == ("retrieval_only", False)
    assert check_change(q, a, a) == ("unchanged", False)
    for x in (replace(a, key="other"), replace(a, answer="FALSE")):
        with pytest.raises(ValueError):
            check_change(q, a, x)

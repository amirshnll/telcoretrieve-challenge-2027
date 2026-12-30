from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.order27 import check_change, ready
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
    assert check_change(q, a, replace(a, prompt="New " + a.prompt)) == ("prompt_only", False)
    assert check_change(q, a, a) == ("unchanged", False)
    for x in (replace(a, key="other"), replace(a, answer="FALSE")):
        with pytest.raises(ValueError):
            check_change(q, a, x)


def test_validate_fusion_preserves_parent_and_order() -> None:
    from telco.order27 import verify_fusion

    q = Question("1", "Which term?", {})
    doc = "Rel-19/23_series/23501-j00.md::otel-0.6b::2"
    a = Snapshot("1", [doc], ["first"], "test", "FALSE")
    assert verify_fusion(q, a, a, a) == "parent"
    with pytest.raises(ValueError):
        verify_fusion(q, a, a, replace(a, texts=["other"]))

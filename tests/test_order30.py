from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.order30 import ready, verify_change
from telco.reconcile import Snapshot


def test_public_gate_requires_all_layouts_and_fewer_than_ten_thousand_tokens() -> None:
    assert ready(9999, 155, 50, True, 2460, 0)
    assert not ready(10000, 155, 50, True, 2460, 0)
    assert not ready(9985, 155, 49, True, 2460, 0)
    assert not ready(9985, 155, 50, True, 2460, 1)


def test_require_same_text_and_ids_and_deterministic_answer() -> None:
    q = Question("x", "What applies?", {})
    a = Snapshot("x", ["doc"], ["one"], "ref", "A")
    assert verify_change(q, a, a) == ("unchanged", False)
    assert verify_change(q, a, replace(a, prompt="new", answer="B")) == ("prompt_only", True)
    for x in (
        replace(a, key="y"),
        replace(a, texts=["two"]),
        replace(a, ids=["other"]),
        replace(a, answer="B"),
        replace(a, ids=[]),
    ):
        with pytest.raises(ValueError):
            verify_change(q, a, x)


def test_public_comparison_covers_all_ids_and_never_changes_choices() -> None:
    from telco.order30 import compare_public

    qs = [Question("a", "Claim", {}), Question("b", "Which?", {"A": "First", "B": "Other"})]
    src = [Snapshot(q.id, ["doc"], ["one"], "ref", "A" if q.options else "TRUE") for q in qs]
    dst = [replace(src[0], prompt="new", answer="FALSE"), src[1]]
    assert compare_public(qs, src, dst) == {"tf.changed": 1, "mc.same": 1}
    with pytest.raises(ValueError):
        compare_public(qs[1:], src, dst[1:])
    with pytest.raises(ValueError):
        compare_public(qs, src, [src[0], replace(src[1], prompt="new")])


def test_public_files_are_separate_from_frozen_parent() -> None:
    from telco.order30 import OUT

    assert OUT.name == "phase30"

from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.reconcile import Snapshot
from telco.replication28 import accept, inspect_pair


def test_replay_requires_identical_retrieval_and_lossless_structure() -> None:
    q = Question("1", "Claim", {})
    a = Snapshot("1", ["d"], ["t"], "Passages:\n| t | v |\n\nQuestion: Claim\nTRUE?", "TRUE")
    b = replace(a, prompt="| t | v |\n\nClaim\nTRUE?", answer="FALSE")
    assert inspect_pair(q, a, b) == ("compact", True)
    assert inspect_pair(q, a, a) == ("unchanged", False)
    for bad in (
        replace(b, ids=["other"]),
        replace(b, prompt="v\n\nClaim\nTRUE?"),
        replace(b, prompt=b.prompt + " altered"),
    ):
        with pytest.raises(ValueError):
            inspect_pair(q, a, bad)


def test_repeat_and_layout_agreement_required() -> None:
    assert accept(9928, 155, 50, True, [(2460, 0)])
    assert not accept(9928, 155, 50, True, [(2459, 0), (1, 1)])
    assert not accept(9928, 155, 49, True, [(2460, 0)])
    assert not accept(9928, 155, 50, False, [(2460, 0)])


def test_public_comparison_covers_interleaved_true_false_and_mc() -> None:
    from telco.replication28 import effects

    qs = [Question("1", "Claim", {}), Question("2", "Pick", {"A": "First", "B": "Second"})]
    src = [Snapshot(q.id, ["doc"], ["text"], "ref", "A" if q.options else "TRUE") for q in qs]
    assert effects(qs, src, src)["unchanged"] == 2
    with pytest.raises(ValueError):
        effects(qs[1:], src, src[1:])
    with pytest.raises(ValueError):
        effects(qs, src, src[::-1])

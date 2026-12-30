from dataclasses import replace

import pytest

from telco.reconcile import Snapshot
from telco.report23 import check_evidence, transition


def test_retrieval_extension_and_conflicting_evidence() -> None:
    a = Snapshot("id", ["a"], ["first"], "prompt", "A")
    b = replace(a, ids=["a", "b"], texts=["first", "extra"])
    check_evidence(a, b)
    with pytest.raises(ValueError):
        check_evidence(b, a)
    with pytest.raises(ValueError):
        check_evidence(a, replace(b, texts=["other", "extra"]))
    with pytest.raises(ValueError):
        check_evidence(a, replace(a, key="new"))


def test_separate_prompt_and_prediction_changes() -> None:
    assert transition(True, True) == "retained"
    assert transition(False, True) == "gain"
    assert transition(True, False) == "loss"
    assert transition(False, False) == "unresolved"

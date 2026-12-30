from dataclasses import replace

import pytest

from telco.paired27 import consistent, sources
from telco.reconcile import Snapshot


def test_replay_does_not_mix_holdouts() -> None:
    src, base, target = sources("previous_original")
    assert src.name == "original" and src.parent.name == "p26bank"
    assert base.name == "p27previous_original" and target.name == "p27sprevious_original"
    with pytest.raises(ValueError):
        sources("official")


def test_no_label_or_unstable_generation_with_identical_prompt() -> None:
    x = Snapshot("a", ["doc"], ["body"], "ask", "A")
    assert not consistent(x, x)
    assert consistent(x, replace(x, prompt="new"))
    for y in (replace(x, key="b"), replace(x, ids=["other"]), replace(x, answer="B")):
        with pytest.raises(ValueError):
            consistent(x, y)

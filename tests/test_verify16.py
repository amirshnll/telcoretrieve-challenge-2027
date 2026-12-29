from dataclasses import replace

import pytest

from telco.reconcile import Snapshot
from telco.validation import Result
from telco.verify16 import PHASES, adjust, contrasts, drift_counts, partition, summarize


def test_controls_and_multiplicity() -> None:
    row = Result("1", "23", "actor", "tf", "TRUE", "TRUE", 100, 1, 1, True, "correct")
    wrong = replace(row, answer="FALSE", outcome="generator")
    panel = {k: [wrong] for k in PHASES}
    panel["16"] = [row]
    assert contrasts(panel)["guard"]["gained"] == 1
    assert len(contrasts(panel)) == 8
    assert partition(panel, ["entity"])["entity"]["16"]["correct"] == 1
    with pytest.raises(ValueError):
        summarize({"16": [row]})
    with pytest.raises(ValueError):
        contrasts({**panel, "9": [replace(row, key="2")]})
    assert adjust([0.001, 0.005] + [0.95] * 6) == pytest.approx([0.008, 0.035] + [1.0] * 6)
    with pytest.raises(ValueError):
        adjust([0.001])


def test_separate_prompt_and_passage_changes() -> None:
    a = Snapshot("q", ["1"], ["first"], "old", "A")
    b = replace(a, ids=["2"], texts=["second"])
    info = drift_counts([a], [b])
    assert info["retrieval"] == 1 and info["prompts"] == 0 and info["answers"] == 0
    with pytest.raises(ValueError):
        drift_counts([a], [replace(b, key="other")])

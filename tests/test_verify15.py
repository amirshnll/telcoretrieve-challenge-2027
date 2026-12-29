from dataclasses import replace

import pytest

from telco.reconcile import Snapshot
from telco.validation import Result
from telco.verify15 import PHASES, check_replay, contrasts, merge_panels, summarize


def test_paired_contrasts() -> None:
    row = Result("1", "23", "actor", "tf", "TRUE", "TRUE", 100, 1, 1, True, "correct")
    wrong = replace(row, answer="FALSE", outcome="generator")
    panel = {k: [wrong] for k in PHASES}
    panel["15"] = [row]
    assert contrasts(panel)["14"]["gained"] == 1
    assert contrasts(panel)["13"]["holm"] == 1
    assert len(merge_panels(panel, panel)["15"]) == 2
    with pytest.raises(ValueError):
        summarize({"15": [row]})
    with pytest.raises(ValueError):
        contrasts({**panel, "9": [replace(row, key="2")]})


def test_match_prefix_and_reproduction() -> None:
    snap = Snapshot("q", ["1", "2"], ["first", "second"], "prompt", "A")
    check_replay(snap, snap, 2, True)
    check_replay(snap, replace(snap, ids=["1"], texts=["first"]), 1, False)
    with pytest.raises(ValueError):
        check_replay(snap, replace(snap, answer="C"), 2, True)
    with pytest.raises(ValueError):
        check_replay(snap, replace(snap, ids=["2", "1"]), 2, False)

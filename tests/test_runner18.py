from pathlib import Path

import pytest

from telco.eighteen import MODES
from telco.runner18 import choose, freeze, plans, selected


def test_batches() -> None:
    assert [r.mode for r in plans("main", "align")] == ["stable", "align"]
    assert plans("live", "units")[0].old == ""
    assert plans("official", "align")[0].bank == ""
    assert plans("repeat", "align")[0].old == "p18ref18"
    assert len(plans("early", "units") + plans("recent", "units")) == 9
    assert {r.mode for r in plans("dev", "pair")} == set(MODES)
    assert not {r.bank for r in plans("dev", "pair")} & {"p18blind", "p18rewrite"}
    with pytest.raises(ValueError):
        plans("bogus", "align")


def test_selection(tmp_path: Path) -> None:
    scores = {m: (340, 165, 155, 40000) for m in MODES}
    scores["units"] = (341, 160, 150, 50000)
    assert choose(scores) == "units"
    scores["strict"] = (341, 160, 153, 52000)
    assert choose(scores) == "strict"
    scores["align"] = (341, 160, 153, 49000)
    assert choose(scores) == "align"
    freeze(tmp_path, scores)
    assert selected(tmp_path) == "align"
    with pytest.raises(FileExistsError):
        freeze(tmp_path, scores)
    with pytest.raises(ValueError):
        choose({})
    with pytest.raises(ValueError):
        choose({**scores, "pair": (401, 123, 100, 20000)})

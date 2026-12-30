from dataclasses import replace

import pytest

from telco.rank26 import MODES
from telco.trial26 import Score, choose


def test_selects_by_worst_support_then_rank_and_cost() -> None:
    panels = {
        k: [Score(m, 100, 75, 91, 97, 80.0, 915, 0) for m in MODES] for k in ("dev", "practice")
    }
    assert choose(panels) == "balanced"
    panels["dev"][0] = replace(panels["dev"][0], support=96, mrr=83.0)
    assert choose(panels) == "precision"
    panels["practice"][1] = replace(panels["practice"][1], n=99)
    with pytest.raises(ValueError):
        choose(panels)
    with pytest.raises(ValueError):
        choose({"dev": panels["dev"]})

from dataclasses import replace

import pytest

from telco.bank27 import eligible, paths
from telco.synthesis import Fact


def test_never_reuse_development_family_or_historical_chunks() -> None:
    a = Fact("a", "23.501", "rule", "First", "AMF", "The first.")
    b = Fact("b", "23.501-1", "rule", "Second", "AMF", "The next.")
    c = replace(b, spec="38.211", doc="c", stem="Third", evidence="A third.")
    assert eligible([a, b, c], {a}, {a.family}) == [c]
    assert eligible([replace(c, doc="a"), replace(c, evidence="The first.")], {a}, set()) == []


def test_control_retrieval_cannot_use_another_wording() -> None:
    for key in ("original", "rewrite"):
        first, next_run = paths(key)
        assert first.name == next_run.old == "p27" + key + "18a"
        assert first.bank == next_run.bank == "p27bank/" + key
    with pytest.raises(ValueError):
        paths("official")


def test_all_prior_fresh_panels_are_excluded() -> None:
    from telco.bank27 import BANKS_TO_SKIP

    assert {"p25bank/original", "p26bank/original"} <= set(BANKS_TO_SKIP)

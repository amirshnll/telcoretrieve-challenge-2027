from dataclasses import replace

import pytest

from telco.runner15 import Run
from telco.validation import Result
from telco.verify18 import compare_routes, contrast, partition, summarize, verify_metadata


def test_paired_statistics() -> None:
    x = Result("1", "23", "actor", "tf", "TRUE", "TRUE", 80, 1, 1, True, "correct")
    y = replace(x, answer="FALSE", outcome="generator")
    g = {"16": [y], "17s": [x], "18": [x]}
    assert summarize(g)["18"]["correct"] == 1
    assert contrast(g)["16"]["fixed"] == 1
    assert contrast(g)["17s"]["introduced"] == 0
    assert partition(g, ["a"])["a"]["16"]["fn"] == 1
    with pytest.raises(ValueError):
        summarize({"16": [x]})
    with pytest.raises(ValueError):
        summarize({**g, "18": [replace(x, key="2")]})
    with pytest.raises(ValueError):
        partition(g, [])


def test_audit_guards() -> None:
    compare_routes("pair", "pair")
    with pytest.raises(ValueError):
        compare_routes("a", "b")
    run = Run("blind", "old", "new", "align")
    verify_metadata(run, "old", "align")
    with pytest.raises(ValueError):
        verify_metadata(run, "old", "pair")
    with pytest.raises(ValueError):
        verify_metadata(run, "new", "align")

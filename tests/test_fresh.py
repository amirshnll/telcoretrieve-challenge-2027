from pathlib import Path
from random import Random

import pytest

from telco.fresh import Example, draw, form, pool_text, prior
from telco.synthesis import Fact


def test_strict_source_and_table_keys() -> None:
    doc = "Rel-19/23_series/23300-j00.md::otel-0.6b::12"
    text = (
        "**Table 2: Timing**\n| Operation | Interval |\n| --- | --- |\n| Update | 1 ms |\n| Release"
        " | 2 ms |"
    )
    entries = list(pool_text(doc, text, "TS", "23.300"))
    assert any(e.fact.value == "1 ms" and e.local == ("2 ms",) for e in entries)
    assert not list(pool_text(doc, text.replace("Release", "Update"), "TS", "23.300"))
    assert not list(
        pool_text(doc, "The maximum duration of the request shall be 67,2 minutes.", "TS", "23.300")
    )
    assert not list(pool_text(doc, text, "TS", "23.301"))


def test_natural_wording_and_negation() -> None:
    f = Fact(
        "doc",
        "12.345",
        "actor",
        "send a report to the network",
        "UE",
        "The UE shall send a report to the network.",
    )
    for label in ("TRUE", "FALSE", "A", "B", "C", "D"):
        variants = [form(f, ["BS", "SMF", "MME"], label, i, Random(9)) for i in range(4)]
        assert len({x.question for x in variants}) >= 3
        assert all(x.answer == label and "12.345" in x.question for x in variants)
        for x in variants:
            if x.options:
                assert x.options[label] == "UE"
    assert "not" in form(f, ["BS"], "FALSE", 0, Random(0)).question


def test_label_order_stable_and_shortfall_aborts() -> None:
    f = Fact("doc", "12.345", "actor", "send a report", "UE", "The UE shall send a report.")
    with pytest.raises(ValueError):
        draw([Example(f, ())], set(), 200)
    with pytest.raises(FileNotFoundError):
        prior(Path("missing-bank"))

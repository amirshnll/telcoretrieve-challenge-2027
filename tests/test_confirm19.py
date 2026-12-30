from dataclasses import replace
from pathlib import Path

import pytest

from telco.confirm19 import Confirm, counts, integrity, profile
from telco.precision19 import Precision
from telco.study19 import LABELS
from telco.validation import Result


def test_groups() -> None:
    c = Confirm(Path("x"), "c19", Precision("wide"))
    assert c.runs("main")[0].name == "c19main"
    assert c.runs("transfer")[0].bank == "p19transfer"
    assert c.runs("transfer")[0].old == "extra19align"
    assert c.runs("official")[0].name == "c19official"


def test_transfer() -> None:
    a = Result("1", "23", "actor", "mc", "A", "A", 85, 1, 1, True, "correct")
    p = {k: [a] for k in LABELS}
    assert counts(p) == dict.fromkeys(LABELS, 1)
    assert profile(p)["lost"] == 0
    q = {**p, "19": [replace(a, answer="B", outcome="generator")]}
    assert profile(q)["lost"] == 1
    assert not integrity({"passed": True}, counts(q))
    assert integrity({"passed": True}, counts(p))
    assert not integrity({"passed": False}, counts(p))
    with pytest.raises(ValueError):
        integrity({}, counts(p))


def test_isolated_transfer() -> None:
    run = Confirm(Path("x"), "p19", Precision("wide")).runs("transfer")[0]
    assert run.bank != run.name

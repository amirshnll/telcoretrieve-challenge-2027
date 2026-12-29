from dataclasses import replace

import pytest

from telco.envelope13 import framed, transition
from telco.synthesis import Fact

row = "| Release | 110 |"
f = Fact("a", "23.111", "field", 'Table 1: Rules, Key "Release", column "Code"', "110", row)
doc = "Table 1: Rules\n| Key | Code |\n|---|---|\n" + row


def test_full_header() -> None:
    assert framed(f, doc) == "Table 1: Rules\n| Key | Code |\n" + row
    with pytest.raises(ValueError):
        framed(f, doc.replace("Table 1", "Table 2"))
    with pytest.raises(ValueError):
        framed(replace(f, evidence="missing"), doc)


def test_transitions() -> None:
    assert transition(True, False) == "lost"
    assert transition(False, True) == "gained"
    assert transition(True, True) == "both"
    assert transition(False, False) == "neither"

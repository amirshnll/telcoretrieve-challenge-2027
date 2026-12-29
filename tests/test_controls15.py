from dataclasses import replace

import pytest

from telco.controls15 import context, drift
from telco.synthesis import Fact
from telco.validation import Result


def test_column_context() -> None:
    f = Fact(
        "d",
        "23.401",
        "field",
        'Table 1: Rules, Key "Release", column "Mode"',
        "R",
        "| Release | R |",
    )
    text = "Table 1: Rules\n| Key | Mode |\n|---|---|\n| Release | R |"
    hit = context(f, text)
    assert hit.doc_id == "d" and "Mode" in hit.text
    with pytest.raises(ValueError):
        context(f, "No evidence")


def test_attribution_does_not_count_correct_cases() -> None:
    x = Result("1", "23", "actor", "tf", "FALSE", "TRUE", 100, 1, 1, True, "generator")
    y = replace(x, answer="FALSE", outcome="correct")
    assert drift([x], [x], [y])["rescued_by_source"] == 1
    assert drift([x], [x], [x])["persistent"] == 1
    assert drift([y], [x], [x])["persistent"] == 0
    with pytest.raises(ValueError):
        drift([x], [y], [replace(y, truth="TRUE")])

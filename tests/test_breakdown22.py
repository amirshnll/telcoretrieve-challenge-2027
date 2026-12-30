from dataclasses import replace

import pytest

from telco.breakdown22 import paired, style_type
from telco.validation import Result


def test_paired_outcomes() -> None:
    a = Result("q", "r", "x", "tf", "TRUE", "TRUE", 9, 1, 1, True, "ok")
    b = replace(a, key="q2", answer="FALSE", outcome="generator")
    c = replace(a, key="q3")
    result = paired([a, b, c], ["TRUE", "TRUE", "FALSE"])
    assert result == {"n": 3, "original": 2, "rewrite": 2, "both": 1, "same": 1}
    with pytest.raises(ValueError):
        paired([a], [])
    with pytest.raises(ValueError):
        paired([a, a], ["TRUE", "TRUE"])


def test_separate_prompt_prefix_from_substitution() -> None:
    assert style_type("A", "Select the answer. A") == "prefix"
    assert style_type("A", "Evaluate this claim. A") == "prefix"
    assert style_type("A", "B") == "substitution"
    with pytest.raises(ValueError):
        style_type("A", "A")

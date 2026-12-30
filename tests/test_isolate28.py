from dataclasses import replace

import pytest

from telco.isolate28 import compare_scores, diagnostic
from telco.validation import Result


def test_supplement_never_uses_holdout_performance() -> None:
    assert diagnostic("base") == "compact"
    assert diagnostic("lean") == "compact"
    assert diagnostic("compact") is None
    with pytest.raises(ValueError):
        diagnostic("other")


def test_report_gains_losses_and_format_specific_impact() -> None:
    a = Result("1", "f", "rule", "tf", "TRUE", "TRUE", 89, 1, 1, True, "correct")
    b = replace(a, key="2", kind="mc", truth="A", answer="B")
    ref = [a, b]
    alt = [replace(a, answer="FALSE"), replace(b, answer="A", tokens=85)]
    assert compare_scores(ref, alt) == {
        "mc": {"gained": 1, "lost": 0, "tokens_saved": 4},
        "tf": {"gained": 0, "lost": 1, "tokens_saved": 0},
    }
    with pytest.raises(ValueError):
        compare_scores(ref, alt[::-1])

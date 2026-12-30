from dataclasses import replace

from telco.report24 import proof, recovery
from telco.synthesis import Fact
from telco.validation import Result


def test_binding_diagnostic_separates_exact_and_extracted() -> None:
    f = Fact("d", "23.1", "pair", '"A" and "B" in "C"', "Yes / No", "source text")
    assert proof(f, "source text") == "full"
    assert proof(f, "C (A, B): Yes / No") == "bound"
    assert proof(f, "C (A, B): No / Yes") == "other"
    assert proof(replace(f, kind="rule"), "C (A, B): Yes / No") == "other"


def test_recovery_tracks_old_and_new_mistakes() -> None:
    x = Result("q", "r", "x", "tf", "TRUE", "FALSE", 1, 0, 0, False, "compression")
    y = replace(x, answer="TRUE", outcome="correct")
    assert recovery(x, y) == "recovered"
    assert recovery(y, x) == "introduced"
    assert recovery(x, x) == "still_wrong"
    assert recovery(x, replace(x, outcome="generator")) == "still_wrong"
    assert not recovery(y, y)

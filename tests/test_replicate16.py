from dataclasses import replace
from pathlib import Path

import pytest

from telco.reconcile import Snapshot
from telco.replicate16 import intersections, manifest, parity
from telco.validation import Result


def test_full_trace_not_only_answers() -> None:
    a = Snapshot("q", ["1"], ["first"], "old", "A")
    assert parity([a], [a], "abcd", "abcd")["exact"]
    assert not parity([a], [replace(a, ids=["2"])], "abcd", "abcd")["exact"]
    assert not parity([a], [a], "a", "b")["exact"]
    with pytest.raises(ValueError):
        parity([a], [], "a", "b")


def test_crossed_errors() -> None:
    a = Result("1", "23", "field", "tf", "FALSE", "TRUE", 100, 1, 1, True, "generator")
    b = replace(a, answer="FALSE", outcome="correct")
    row = intersections([a], [b], ["field"])["field.tf"]
    assert row["n"] == 1 and row["gained"] == 1 and row["lost"] == 0
    with pytest.raises(ValueError):
        intersections([a], [b], [])


def test_separate_check_only_file(tmp_path: Path) -> None:
    a = tmp_path / "original"
    b = tmp_path / "inference"
    a.write_text("aaa  telco/sixteen.py\nbbb  tests/test_verify16.py\n")
    b.write_text("aaa  telco/sixteen.py\n")
    assert manifest(a, b) == 1
    b.write_text("xxx  telco/sixteen.py\n")
    with pytest.raises(ValueError):
        manifest(a, b)

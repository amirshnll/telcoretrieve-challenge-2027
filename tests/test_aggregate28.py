from dataclasses import replace

import pytest

from telco.aggregate28 import combine, overlap
from telco.synthesis import Fact
from telco.validation import Result


def test_namespaces_allow_repeated_ids_but_not_duplicated_tasks() -> None:
    a = Result("1", "f", "rule", "tf", "TRUE", "TRUE", 89, 1, 1, True, "correct")
    group = {"v": [a], "z": [a]}
    result = combine([group, group], ("v", "z"))
    assert len({r.key for r in result["v"]}) == 2
    assert {r.family for r in result["v"]} == {"f"}
    for invalid in ({"v": [a]}, {"v": [a], "z": [replace(a, key="2")]}, {"v": [a, a], "z": [a, a]}):
        with pytest.raises(ValueError):
            combine([group, invalid], ("v", "z"))


def test_count_shared_families_independently_of_exact_matches() -> None:
    a = Fact("d1", "23.501", "rule", "Timer shall run", "timer", "source")
    b = replace(a, doc="d2", stem="Another rule", evidence="new")
    assert overlap([[a], [b]]) == {"n": 2, "families": 1, "shared_families": 1}
    for dup in (replace(b, doc=a.doc), replace(b, evidence="SOURCE"), replace(b, stem=a.stem)):
        with pytest.raises(ValueError):
            overlap([[a], [dup]])

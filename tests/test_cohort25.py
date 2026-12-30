from dataclasses import replace

import pytest

from telco.cohort25 import split, validate
from telco.synthesis import Fact
from telco.validation import Result


def test_new_source_and_family_are_different_requirements() -> None:
    old = Fact("a", "23.501", "rule", "First", "AMF", "The first.")
    same = Fact("b", "23.501-1", "rule", "Second", "AMF", "The next.")
    fresh = replace(same, spec="38.211", doc="c", stem="Third", evidence="A third.")
    assert validate([same, fresh], {old}, set(), {old.family}) == [False, True]
    with pytest.raises(ValueError):
        validate([fresh], {old}, {fresh.family}, set())
    with pytest.raises(ValueError):
        validate([replace(fresh, doc="a")], {old}, set(), set())


def test_split_preserves_question_membership_and_rejects_misalignment() -> None:
    x = Result("q", "r", "x", "tf", "TRUE", "TRUE", 1, 0, 0, False, "correct")
    y = replace(x, key="q2")
    assert split([x, y], [False, True]) == [y]
    with pytest.raises(ValueError):
        split([x, y], [False])
    with pytest.raises(ValueError):
        split([x], [False])

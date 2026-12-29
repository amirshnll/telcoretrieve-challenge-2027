from dataclasses import replace

import pytest

from telco.phase14 import impact, partition_errors, passage_only, restore, verdict
from telco.validation import Result


def test_recovery_and_persistence() -> None:
    a = Result("1", "23", "actor", "tf", "FALSE", "TRUE", 100, 1, 1, True, "generator")
    b = replace(a, answer="FALSE", outcome="correct", tokens=95)
    assert impact([a], [b])["fixed"] == 1
    assert impact([b], [a])["introduced"] == 1
    assert restore([b], [a], [b])["recovered"] == 1
    assert partition_errors([a], [b], [a], ["definition"])["persistent"] == 0
    with pytest.raises(ValueError):
        impact([a], [replace(b, key="2")])


def test_no_automatic_promotion() -> None:
    assert verdict(0.1, 0.2, 0.3, 1, False) == "retain"
    assert verdict(-0.2, 0.5, 0.3, 0, True) == "retain"
    assert verdict(0.2, 0.3, 0.3, 0, True) == "candidate"


def test_extract_does_not_compare_instructions() -> None:
    prompt = "Passages:\nThe actual source.\n\nQuestion: Q"
    assert passage_only("Instruction\n\n" + prompt) == passage_only(prompt)
    assert passage_only(prompt) != passage_only(prompt.replace("actual", "different"))
    with pytest.raises(ValueError):
        passage_only("Invalid")

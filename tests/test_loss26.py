from dataclasses import replace

import pytest

from telco.loss26 import explain
from telco.validation import Result


def test_separate_lost_tail_from_missed_reference_and_unverified_support() -> None:
    a = Result("q", "s", "rule", "tf", "TRUE", "TRUE", 89, 8, 7, True, "correct")
    b = replace(a, rank=0, support=0, answer="FALSE", outcome="retrieval", retained=False)
    assert explain(a, b) == "tail_removed"
    assert explain(replace(a, support=1), b) == "top_five_removed"
    assert explain(replace(a, support=0), b) == "neither_literal"
    assert explain(a, replace(b, support=1)) == "literal_present"
    with pytest.raises(ValueError):
        explain(a, a)
    with pytest.raises(ValueError):
        explain(a, replace(b, topic="number"))

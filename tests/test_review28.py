from dataclasses import replace

import pytest

from telco.review28 import changes, join
from telco.validation import Result


def test_add_candidate_without_changing_parent_or_losing_ids() -> None:
    a = Result("1", "f", "rule", "tf", "TRUE", "TRUE", 89, 1, 1, True, "correct")
    b = replace(a, answer="FALSE")
    old = {"27": [a], "28": [a]}
    result = join(old, [b])
    assert "28s" not in old and result["28s"] == [b]
    assert changes(result)["27"]["lost"] == 1
    assert changes(result)["28"]["gained"] == 0
    with pytest.raises(ValueError):
        join(old, [replace(a, truth="FALSE")])
    with pytest.raises(ValueError):
        join(result, [a])

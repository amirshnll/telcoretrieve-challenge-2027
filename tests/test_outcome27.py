from dataclasses import replace

import pytest

from telco.outcome27 import delta, score
from telco.validation import Result


def test_separate_prompt_effects_by_question_type() -> None:
    a = Result("q", "s", "rule", "tf", "TRUE", "TRUE", 89, 1, 1, True, "correct")
    b = replace(a, answer="FALSE")
    mc = replace(a, key="2", kind="mc", truth="A", answer="A")
    assert delta([b, mc], [a, mc])["gained"] == 1
    assert score([a, mc])["correct"] == 2
    with pytest.raises(ValueError):
        delta([a], [replace(b, truth="FALSE")])
    with pytest.raises(ValueError):
        score([a])

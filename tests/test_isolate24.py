import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.isolate24 import attribution, swap


def test_replace_context_only_on_original_surface() -> None:
    q = Question("x", "Which?", {"A": "left", "B": "right"})
    original = "Passages:\nfirst\n\nQuestion: Which?\nB. right\nA. left\nLetter only."
    assert swap(q, original, "second").input_prompt == original.replace("first", "second")
    plain = "first\n\nWhich?\nA. left\nB. right\nLetter"
    assert swap(q, plain, "second").input_prompt == plain.replace("first", "second")
    with pytest.raises(ValueError):
        swap(q, original, " ")


def test_separate_interaction_and_context() -> None:
    assert attribution(False, True, False, True) == "context"
    assert attribution(True, True, False, False) == "format"
    assert attribution(True, False, False, True) == "interaction"
    assert attribution(False, False, False, False) == "stable"

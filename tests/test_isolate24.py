import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.isolate24 import attribution, loss, namespace, swap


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


def test_separate_panel_artifacts() -> None:
    assert namespace("fresh") == ("p24cross", "isolation")
    assert namespace("original") == ("p24crossoriginal", "isolation_original")
    assert namespace("rewrite") == ("p24crossrewrite", "isolation_rewrite")
    with pytest.raises(ValueError):
        namespace("official")


def test_lost_answer_requires_counterfactuals() -> None:
    assert loss(True, False, True, False) == "context"
    assert loss(True, True, False, False) == "format"
    assert loss(True, False, False, False) == "either"
    assert loss(True, True, True, False) == "joint"
    assert not loss(False, True, False, False)
    assert not loss(True, False, False, True)

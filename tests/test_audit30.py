from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.audit30 import validate
from telco.reconcile import Snapshot


def test_only_cue_is_allowed_to_change() -> None:
    q = Question("1", "Claim", {})
    a = Snapshot("1", ["d"], ["One full statement."], "One\n\nClaim\nTRUE?", "TRUE")
    b = replace(a, prompt="One\n\nClaim\nCompare them. TRUE or FALSE?")
    assert validate(q, a, b, "actor") == "same"
    assert validate(q, a, a, "parent") == "same"
    for route in ("budget", "parent", "other"):
        with pytest.raises(ValueError):
            validate(q, a, b, route)
    with pytest.raises(ValueError):
        validate(q, a, replace(b, prompt="Invented.\n\nClaim\nTRUE?"), "actor")
    with pytest.raises(ValueError):
        validate(q, a, replace(b, texts=["drift"]), "actor")


def test_no_change_to_mc_even_if_passage_is_valid() -> None:
    q = Question("1", "Select", {"A": "First", "B": "Other"})
    x = Snapshot("1", ["d"], ["excerpt"], "excerpt\n\nSelect\nFirst\nOther", "A")
    with pytest.raises(ValueError):
        validate(q, x, replace(x, prompt=x.prompt + "?"), "rows")

from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.adaptive12 import body
from telco.controls16 import Neutral, diagnosis, source_names
from telco.sixteen import Policy
from telco.validation import Result


def test_same_passages_no_special_instruction() -> None:
    h = SearchResult(
        "The AMF shall send a release notification to the UE.", 0, {}, "Rel-19/file::1"
    )
    q = ChallengeQuestion("qid", "The SMF has to send a release notification to the UE.", {})
    p = Neutral("anchor")(q, [h], 4096)
    assert "Claim:" not in p.input_prompt
    assert body(p, q) == body(Policy("anchor")(q, [h], 4096), q)
    assert source_names(True) == ("p16rewrite", "p16alternate16", "p16alt")
    assert source_names(False) == ("p16blind", "p16ref16", "p16")


def test_distinguish_rescue_and_degradation() -> None:
    a = Result("1", "23", "actor", "tf", "FALSE", "TRUE", 100, 1, 1, True, "generator")
    b = replace(a, answer="FALSE", outcome="correct")
    assert diagnosis([a], [a], [b])["rescued_by_source"] == 1
    assert diagnosis([b], [a], [b])["neutral_losses"] == 1
    assert diagnosis([a], [a], [a])["persistent"] == 1
    with pytest.raises(ValueError):
        diagnosis([a], [a], [replace(b, key="other")])

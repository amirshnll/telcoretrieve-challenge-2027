from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.attribution13 import Evidence, neutral, persistence
from telco.validation import Result

x = Result("1", "23", "actor", "tf", "FALSE", "TRUE", 50, 1, 1, True, "generator")
y = replace(x, key="2", truth="TRUE", outcome="correct")


def test_counterfactual() -> None:
    changed = replace(x, answer="FALSE", outcome="correct")
    assert persistence([[x, y], [x, y], [x, y]]) == {"1"}
    assert not persistence([[x, y], [changed, y], [x, y]])
    with pytest.raises(ValueError):
        persistence([[x, y], [y, x], [x, y]])


def test_reference_is_verbatim() -> None:
    q = ChallengeQuestion("xx", "Is it required?", {})
    hits = [SearchResult("A value is required.", 0, {}, "Rel-19/file::1")]
    assert "A value is required." in neutral(q, hits, 4096).input_prompt
    assert Evidence({"Is it required?": hits})(q.question) == hits
    with pytest.raises(ValueError):
        Evidence({})(q.question)
    with pytest.raises(ValueError):
        neutral(q, hits + hits, 4096)

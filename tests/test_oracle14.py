import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.oracle14 import fixed, oracle, passage
from telco.synthesis import Fact


def test_oracle_header_and_source() -> None:
    f = Fact("doc", "23.901", "field", "Table 1", "X", "| A | X |")
    text = "Table 1: Rules\n| Key | Mode |\n|---|---|\n| A | X |"
    body = passage(f, text)
    assert "Mode" in body and f.evidence in body
    with pytest.raises(ValueError):
        passage(f, "missing")


def test_multi_and_neutral() -> None:
    q = ChallengeQuestion("qid", "Both claims are true.", {})
    hits = [SearchResult(s, 0, {}, "Rel-19/file::" + s) for s in ("first", "second")]
    p = oracle(q, hits, 4096)
    assert "first\nsecond" in p.input_prompt
    assert fixed(q, [hits[0]], 4096).input_prompt.endswith("TRUE or FALSE?")
    with pytest.raises(ValueError):
        oracle(q, [], 4096)

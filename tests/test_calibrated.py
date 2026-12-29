import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.calibrated import calibrated
from telco.eighth import prompt


def test_conversion_keeps_evidence_and_options() -> None:
    doc = "Time is 2 seconds."
    hits = [SearchResult(doc, 0, {}, "Rel-19/file")]
    for q in (
        ChallengeQuestion("x", "What is the duration?", {"A": "2000 ms", "B": "400 ms"}),
        ChallengeQuestion("x", "The duration is 400 ms.", {}),
    ):
        p = calibrated(q, hits, 4096)
        assert p.input_prompt.count("2000 ms") == 1 + int(bool(q.options))
        assert p.input_prompt.index("2 seconds = 2000 ms") > p.input_prompt.index(q.question)
        assert p.n_tokens == count_tokens(p.input_prompt)
        assert doc in p.input_prompt and "400 ms" in p.input_prompt
        with pytest.raises(ValueError):
            calibrated(q, hits, 12)


def test_unchanged_when_no_conversion() -> None:
    q = ChallengeQuestion("x", "Does the terminal transmit data?", {})
    hits = [SearchResult("A terminal may transmit data.", 0, {}, "Rel-19/file")]
    assert calibrated(q, hits, 4096) == prompt(q, hits, 4096)

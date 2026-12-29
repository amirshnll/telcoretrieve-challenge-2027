import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.balanced import prompt
from telco.context_report import unpack
from telco.tenth import select, shrink


def test_protect_direct_table_and_literal_measurements() -> None:
    h = [
        SearchResult(
            "Table 1: Cells\n| Name | Status |\n|---|---|\n| Link | UP |", 0, {}, "Rel-19/file::0"
        )
    ]
    q = ChallengeQuestion("q", 'In Table 1, the status of "Link" is "UP".', {})
    assert select(32)(q, h, 4096) == prompt(q, h, 4096)
    assert not shrink("The rate is [value].", "The rate is 20 ms.")
    assert shrink("Why is access delayed?", "Access requires coding.")


def test_quota_and_qualifier_protection() -> None:
    q = ChallengeQuestion("q", "The system can receive data unless access has failed.", {})
    hits = [
        SearchResult("Data can be received. However, access must succeed.", 0, {}, "Rel-19/file::1")
    ]
    p = select(30)(q, hits, 4096)
    assert "exception" in p.input_prompt and "access must succeed" in p.input_prompt
    assert unpack(p.input_prompt, q.question, 150).total == p.n_tokens
    with pytest.raises(ValueError):
        select(30)(q, hits, 1)


def test_follow_column_alignment_in_protected_table() -> None:
    q = ChallengeQuestion("q", "What is the offset at 16 kHz in Table A.2?", {"A": "4", "B": "9"})
    t = (
        "Table A.2: Delay\n| Rate | 8000 Hz | 16000 Hz |\n|---|---|---|\n| Offset (samples) | 4"
        " | 9 |"
    )
    h = [SearchResult(t, 0, {}, "Rel-19/file::1")]
    assert "16000 Hz" in select(30)(q, h, 4096).input_prompt

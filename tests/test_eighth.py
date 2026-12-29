import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.candidates import Candidate
from telco.eighth import Anchor, enriched, evidence, prompt, select


def hit(s: str) -> SearchResult:
    return SearchResult(s, 0, {}, "Rel-19/file")


def test_match_heading_over_similar_clause_and_keep_condition() -> None:
    q = ChallengeQuestion(
        "a", "In clause 4.1 what latency applies to UE in idle mode?", {"A": "8 ms", "B": "12 ms"}
    )
    docs = [
        hit("## 4.10 Latency\nThe UE in idle mode has latency of 12 ms."),
        hit("## 4.1 Time limits\nWhen the UE is in idle mode, the delay is 8 ms unless suspended."),
    ]
    result = evidence(q, docs)
    assert "8 ms unless suspended" in result and "12 ms" not in result
    assert "4.1" in result
    assert Anchor(q.question).score(docs[1].text) > Anchor(q.question).score(docs[0].text)


def test_header_metadata_and_unique_table_record() -> None:
    q = ChallengeQuestion(
        "a",
        'What term is defined as "Endpoint supplying mapping data"?',
        {"A": "Source", "B": "Client"},
    )
    docs = [
        hit("The endpoint supplying mapping data shall be active."),
        hit("**Source:** Endpoint supplying mapping data."),
    ]
    assert "**Source:**" in evidence(q, docs)
    q = ChallengeQuestion(
        "b", 'Which code is shown in Table 2 for "Read"?', {"A": "101", "B": "100"}
    )
    raw = "**Table 2: Actions**\n| Action | Code |\n|---|---|\n| Write | 100 |\n| Read | 101 |"
    content = evidence(q, [hit(raw)])
    assert "Code" in content and "101" in content and "100" not in content


def test_conversion_and_polarity_kept_in_real_prompt() -> None:
    q = ChallengeQuestion("a", "The buffer must not exceed four octets.", {})
    p = prompt(q, [hit("The buffer shall not exceed 32 bits.")], 4096)
    assert "32 bits = 4 octets" in p.input_prompt and "not" in p.input_prompt
    assert q.question in p.input_prompt and "TRUE" in p.input_prompt and "FALSE" in p.input_prompt
    assert p.n_tokens == count_tokens(p.input_prompt)
    with pytest.raises(ValueError):
        prompt(q, [hit("The buffer shall not exceed 32 bits.")], 10)


def test_preserve_entities_and_exceptions() -> None:
    q = ChallengeQuestion(
        "a",
        "The UE reports activity to the mobility management entity and visitor location register.",
        {},
    )
    s = (
        "The UE reports activity to the VLR.\nThe UE shall notify the MME and VLR of subsequent"
        " activity. However, emergency calls are excluded."
    )
    content = evidence(q, [hit(s)])
    assert "MME and VLR" in content and "emergency calls" in content
    assert count_tokens(content) <= 150


def test_rescore_without_losing_negation() -> None:
    a = Candidate("a", "The radio latency is 10 ms.", 1, 1, 1)
    b = Candidate("b", "The radio delay must not exceed 5 ms.", 2, 2, 1)
    q = "The radio latency must not exceed 0.005 seconds."
    assert enriched(q).startswith(q)
    assert select(q, [a, b])[0].doc == "b"
    assert select(q, []) == []

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.compression import ContextSelector, compact_prompt


def hit(text: str, spec: str = "23.501") -> SearchResult:
    return SearchResult(text, 0, {"spec_number": spec}, "Rel-19/file")


def test_preserve_question_and_options() -> None:
    q = ChallengeQuestion(
        "q", "Which node handles registration in TS 23.501?", {"A": "AMF", "B": "SMF"}
    )
    items = [hit("Noise. " * 100), hit("AMF handles registration.\nAMF handles registration.")]
    prompt = compact_prompt(q, items, 100)
    assert q.question in prompt.input_prompt
    assert "A. AMF" in prompt.input_prompt and "B. SMF" in prompt.input_prompt
    assert prompt.input_prompt.count("AMF handles registration.") == 1
    assert prompt.n_tokens == count_tokens(prompt.input_prompt) <= 100
    assert prompt.input_prompt == prompt.messages[0]["content"]


def test_prioritize_cited_standard_and_keep_negation() -> None:
    question = "UE may attach under TS 23.501."
    items = [hit("The UE may attach.", "23.502"), hit("The UE shall not attach.")]
    assert ContextSelector(question).rank(items)[0] == "The UE shall not attach."
    prompt = compact_prompt(ChallengeQuestion("q", question, {}), items, 128)
    assert "TRUE" in prompt.input_prompt and "FALSE" in prompt.input_prompt


def test_discard_table_separators() -> None:
    items = [hit("|----|-----|\n| key | value |\n| registration | AMF |")]
    ranked = ContextSelector("registration").rank(items)
    assert any("AMF" in line for line in ranked)
    assert all("---" not in line for line in ranked)


def test_refuse_missing_evidence() -> None:
    q = ChallengeQuestion("x", "Question?", {})
    with pytest.raises(ValueError):
        compact_prompt(q, [], 4096)
    with pytest.raises(ValueError):
        compact_prompt(q, [hit("words")], 2)


def test_scoped_part_and_fallback() -> None:
    q = ChallengeQuestion("q", "Which value in TS 38.101-4 applies?", {})
    large = hit("record " * 225, "38.101")
    large.metadata["filename"] = "38101-4.md"
    other = hit("Wrong section.", "38.101")
    other.metadata["filename"] = "38101-3.md"
    assert ContextSelector(q.question).rank([other, large])[0] == large.text.strip()
    prompt = compact_prompt(q, [large], 4096)
    assert large.text.strip() in prompt.input_prompt
    assert prompt.n_tokens <= 4096

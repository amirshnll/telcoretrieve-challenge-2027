import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.focus import focused_prompt


def hit(text: str) -> SearchResult:
    return SearchResult(text, 0, {}, "Rel-19/file")


def test_exact_support_keeps_negation_and_drops_noise() -> None:
    q = ChallengeQuestion(
        "q",
        "The AMF shall send a notification to the serving node. (According to 3GPP TS 23.501)",
        {},
    )
    claim = "The AMF shall not send a notification to the serving node."
    prompt = focused_prompt(q, [hit("Other information. " + claim + " Unrelated noise.")], 4096)
    assert claim in prompt.input_prompt and "noise" not in prompt.input_prompt
    assert q.question in prompt.input_prompt and "FALSE" in prompt.input_prompt
    assert prompt.n_tokens == count_tokens(prompt.input_prompt)


def test_table_uses_header_and_exact_choices() -> None:
    q = ChallengeQuestion(
        "q", "What is the SNR for EPA 5 Hz in Mode B?", {"A": "-5 dB", "B": "0 dB"}
    )
    prompt = focused_prompt(
        q, [hit("| Mode | Channel | SNR |\n|---|---|---|\n| B | EPA 5 Hz | -5 dB |")], 256
    )
    for value in (
        "| Mode | Channel | SNR |",
        "| B | EPA 5 Hz | -5 dB |",
        q.question,
        "A. -5 dB",
        "B. 0 dB",
    ):
        assert value in prompt.input_prompt
    assert prompt.input_prompt == prompt.messages[0]["content"]


def test_fallback_keeps_multiple_passages_and_drops_duplicates() -> None:
    q = ChallengeQuestion(
        "q", "Which component forwards the packet to the serving network?", {"A": "UE", "B": "AMF"}
    )
    prompt = focused_prompt(
        q, [hit("First passage."), hit("First passage."), hit("Another passage.")], 200
    )
    assert prompt.n_passages == 2 and prompt.input_prompt.count("First passage.") == 1
    with pytest.raises(ValueError):
        focused_prompt(q, [], 4096)
    with pytest.raises(ValueError):
        focused_prompt(q, [hit("First passage.")], 2)


def test_explicit_table_references_keep_rows_and_neighbouring_evidence() -> None:
    q = ChallengeQuestion(
        "q",
        "What is the cardinality of msgBody in table 2.4-1 of the request body specification?",
        {"A": "1", "B": "0..1"},
    )
    text = "**Table 2.4-1: Cardinality of request body specification**\n| msgBody | 1 |"
    prompt = focused_prompt(q, [hit(text), hit("Additional requirements apply.")], 4096)
    assert (
        "| msgBody | 1 |" in prompt.input_prompt
        and "Additional requirements apply." in prompt.input_prompt
    )


def test_grounding_marks_evidence_and_checks_entities() -> None:
    from telco.focus import grounded_prompt

    q = ChallengeQuestion("q", "The AMF shall forward the response to the serving network.", {})
    fact = "The SMF shall forward the response to the serving network."
    prompt = grounded_prompt(q, [hit(fact)], 200)
    assert fact in prompt.input_prompt and "FALSE" in prompt.input_prompt
    assert "entity" in prompt.input_prompt and "Question:" in prompt.input_prompt
    assert prompt.n_tokens == count_tokens(prompt.input_prompt)
    mc = ChallengeQuestion("q", "Which value applies?", {"A": "25 ms", "B": "50 ms"})
    result = grounded_prompt(mc, [hit("The delay is 50 ms.")], 200)
    assert "Options:" in result.input_prompt and "B. 50 ms" in result.input_prompt
    with pytest.raises(ValueError):
        grounded_prompt(mc, [], 200)

from pathlib import Path

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.adaptive import extracts, lean_prompt, precise_prompt
from telco.runner import arguments


def hit(text: str) -> SearchResult:
    return SearchResult(text, 0, {}, "Rel-19/file")


def test_preserve_structural_metadata_and_drop_wrong_field() -> None:
    table = (
        "**Table 2.4-1: Request body**\n| Attribute | Type | Cardinality |\n|---|---|---|\n|"
        " ulVolume | Float | 0..1 |\n| dlVolume | Int | 1 |"
    )
    q = ChallengeQuestion(
        "q", "What is the cardinality of dlVolume in Table 2.4-1?", {"A": "1", "B": "0..1"}
    )
    p = precise_prompt(q, [hit(table)], 4096)
    assert "Table 2.4-1: Request body" in p.input_prompt
    assert "| Attribute | Type | Cardinality |" in p.input_prompt
    assert "| dlVolume | Int | 1 |" in p.input_prompt and "ulVolume" not in p.input_prompt
    assert q.question in p.input_prompt and "B. 0..1" in p.input_prompt


def test_numeric_row_respects_sign_and_compact_units() -> None:
    rows = "| SNR | Throughput |\n|---|---|\n| 9.5 dB | 95% |\n| -9.5 dB | 70% |"
    q = ChallengeQuestion("q", "Is the throughput 70% at -9.5dB?", {})
    for builder in (precise_prompt, lean_prompt):
        p = builder(q, [hit(rows)], 200)
        assert "70%" in p.input_prompt.split(q.question)[0] and "95%" not in p.input_prompt
        assert p.n_tokens == count_tokens(p.input_prompt) <= 200
        assert "FALSE" in p.input_prompt and q.question in p.input_prompt
        with pytest.raises(ValueError):
            builder(q, [hit(rows)], 2)


def test_fallback_keeps_noisy_or_ambiguous_evidence() -> None:
    q = ChallengeQuestion(
        "q", "Which mode is supported by TS 23.501 clause 2.7?", {"A": "X", "B": "Y"}
    )
    assert extracts(q, [hit("A passage."), hit("Another passage.")]) == [
        "A passage.",
        "Another passage.",
    ]
    assert (
        "shall not"
        in precise_prompt(q, [hit("The UE shall not request mode X.")], 200).input_prompt
    )
    with pytest.raises(ValueError):
        lean_prompt(q, [], 4096)


def test_live_and_cached_cli() -> None:
    args = arguments(["--output", "run", "--profile", "p.json", "--precise"])
    assert args.builder is precise_prompt and args.profile == Path("p.json")
    with pytest.raises(SystemExit):
        arguments(["--output", "run", "--pool", "hits"])
    with pytest.raises(SystemExit):
        arguments(["--output", "run", "--scoped", "--profile", "p.json"])

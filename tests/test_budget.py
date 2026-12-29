from pathlib import Path

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.budget import ContextBudget, compression
from telco.focus import direct_prompt
from telco.runner import arguments


def hit(body: str) -> SearchResult:
    return SearchResult(body, 0, {}, "Rel-19/file")


def ask(body: str) -> ChallengeQuestion:
    return ChallengeQuestion("q", body, {})


def test_one_complete_sentence_and_no_redundant_passages() -> None:
    goal = "The UE shall activate the timer after RRC release."
    q = ask(goal)
    p = compression(100)(
        q, [hit("Other sentence. " + goal), hit("- " + goal), hit("Unrelated text.")], 4096
    )
    assert p.n_passages == 1
    assert p.input_prompt.count(goal) == 2 and "Other sentence." not in p.input_prompt
    assert p.input_prompt == direct_prompt(q, [hit(goal)], 4096).input_prompt


def test_complementary_sources_and_competing_values() -> None:
    q = ask("Compare LTE and NR latency limits for access.")
    result = ContextBudget(100).choose(
        q,
        [
            hit("LTE latency limit for access is 5 ms."),
            hit("NR latency limit for access is 2 ms."),
            hit("The header is mandatory."),
        ],
    )
    assert len(result) == 2 and all("latency" in s for s in result)
    q = ask("Which delay applies to the ACK timer?")
    data = [hit(f"The delay for the ACK timer is {v} ms.") for v in (10, 20, 10)]
    assert len(ContextBudget(100).choose(q, data)) == 2


def test_select_exact_key_and_header_and_exclude_wrong_table() -> None:
    q = ask("What is the cardinality of DCMediaUpdateReq in Table 2.4-1?")
    text = (
        "**Table 2.4-1: Body**\n| Data type | P | Cardinality |\n| DCMediaUpdateReqId | M | 2 |\n|"
        " DCMediaUpdateReq | M | 1 |"
    )
    data = [hit(text.replace("2.4-1", "2.4-10").replace("1 |", "4 |")), hit(text)]
    result = ContextBudget(100).choose(q, data)
    assert len(result) == 1
    assert "Table 2.4-1:" in result[0] and "ReqId" not in result[0]
    assert "| DCMediaUpdateReq | M | 1 |" in result[0] and "Cardinality" in result[0]


def test_select_signed_table_values_and_render_header_once() -> None:
    table = "| SNR | BLER |\n|---|---|\n| -5 dB | 1% |\n| +5 dB | 0% |"
    q = ask("What is the BLER at -5 dB?")
    assert "+5 dB" not in "\n".join(ContextBudget(100).choose(q, [hit(table)]))
    q = ask("Compare BLER at -5 dB and +5 dB.")
    rows = ContextBudget(100).choose(q, [hit(table)])
    assert len(rows) == 2 and "\n".join(rows).count("SNR") == 1


def test_each_limit() -> None:
    for value in (100, 150, 200, 250):
        check_limits(value)


def check_limits(budget: int) -> None:
    args = arguments(["--output", "run", "--context-budget", str(budget)])
    assert args.output == Path("run")
    q = ChallengeQuestion(
        "q",
        "What is required for Uplink access?",
        {"A": "First", "B": "Second", "C": "Third", "D": "Fourth"},
    )
    data = [
        hit("Noise " * 300 + "Uplink access requires 15 ms of silence " + "after request " * 200)
    ]
    p = args.builder(q, data, 4096)
    context = p.input_prompt.split("Passages:\n")[1].split("\n\nQuestion: ")[0]
    assert 0 < count_tokens(context) <= budget
    assert "Uplink access requires 15 ms" in context
    assert all(v in p.input_prompt for v in q.options.values())
    assert p.n_tokens == count_tokens(p.input_prompt)
    with pytest.raises(ValueError):
        args.builder(q, data, 5)


def test_no_silent_overflow_or_empty_context() -> None:
    with pytest.raises(ValueError):
        ContextBudget(0)
    with pytest.raises(ValueError):
        compression(100)(ask("Why?"), [], 4096)
    with pytest.raises(SystemExit):
        arguments(["--output", "run", "--context-budget", "0"])
    with pytest.raises(SystemExit):
        arguments(["--output", "run", "--direct", "--context-budget", "100"])


def test_long_row_projects_whole_cells_with_column_labels() -> None:
    q = ask("What is the cardinality of rateInfo in Table 2.4-1?")
    text = (
        "| Attribute | Description | Cardinality |\n| rateInfo | "
        + "Detailed explanation " * 150
        + "| 0..1 |"
    )
    result = ContextBudget(100).choose(q, [hit(text)])
    assert "Attribute: rateInfo" in result[0] and "Cardinality: 0..1" in result[0]
    assert "Detailed" not in result[0] and count_tokens(result[0]) <= 100
    assert len(result[0].splitlines()) == 2


def test_guard_keeps_short_evidence_and_respects_the_cap() -> None:
    from telco.budget import guarded

    q = ask("A UE shall activate the timer after RRC release.")
    hits = [hit("### 4.2 UE timer\nA UE shall activate the timer after RRC release.")]
    args = arguments(["--output", "run", "--guarded-budget", "100"])
    assert args.builder(q, hits, 4096) == direct_prompt(q, hits, 4096)
    assert args.builder(q, hits, 4096) == guarded(100)(q, hits, 4096)
    table = ask("What is the cardinality of rateInfo in Table 2.4-1?")
    data = [hit("| Attribute | Cardinality |\n| rateInfo | 1 |\n| amtInfo | 0..1 |")]
    p = guarded(100)(table, data, 4096)
    assert "amtInfo" not in p.input_prompt and "rateInfo | 1" in p.input_prompt
    body = "Other details. " * 180 + "The UE shall activate the timer after RRC release."
    p = guarded(100)(q, [hit(body)], 4096)
    assert count_tokens(p.input_prompt.split("Passages:\n")[1].split("\n\nQuestion: ")[0]) <= 100
    with pytest.raises(SystemExit):
        arguments(["--output", "run", "--context-budget", "100", "--guarded-budget", "100"])


def test_list_intro_does_not_swallow_previous_sentences() -> None:
    from telco.budget import guarded

    q = ask("At which interval does the receiver perform time averaging in clause 4.2?")
    text = (
        "2. The receiver shall perform time averaging at 10 ms intervals. For the other modes:\n-"
        " use 20 ms.\n" + "Other text. " * 200
    )
    p = guarded(100)(q, [hit(text)], 4096)
    assert "perform time averaging at 10 ms intervals." in p.input_prompt
    assert "other modes" not in p.input_prompt

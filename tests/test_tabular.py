from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.focus import direct_prompt
from telco.runner import arguments
from telco.tabular import aligned, tabular_prompt

BODY = "| Name | Type | Presence |\n| CLKPeriod | int | M |"
Q = ChallengeQuestion(
    "q", "What is the presence of CLKPeriod in Table 2.3-1?", {"A": "O", "B": "M"}
)


def hit(body: str) -> SearchResult:
    return SearchResult(body, 0, {}, "Rel-19/file")


def test_alignment_without_markdown_separator() -> None:
    assert arguments(["--output", "run", "--tabular"]).builder is tabular_prompt
    answer = tabular_prompt(Q, [hit(BODY)], 512)
    assert "Name: CLKPeriod" in answer.input_prompt and "Presence: M" in answer.input_prompt
    assert BODY.splitlines()[1] in answer.input_prompt
    assert Q.question in answer.input_prompt and "B. M" in answer.input_prompt
    assert aligned(Q, [hit("**Table 2.3-1: Fields**\n" + BODY.replace("\n", "\n|---|---|---|\n"))])


def test_conservative_fallback() -> None:
    for body in [
        BODY.replace("2.3", "1.3").replace(" | M |", " |"),
        "Table 2.3-12: Other\n" + BODY,
        BODY + "\n| CLKPeriod | int | O |",
        BODY.replace("CLKPeriod", "CLKPeriodId"),
    ]:
        assert aligned(Q, [hit(body)]) is None
        assert tabular_prompt(Q, [hit(body)], 512) == direct_prompt(Q, [hit(body)], 512)
    ordinary = ChallengeQuestion("q", "What is the presence of CLKPeriod?", Q.options)
    assert tabular_prompt(ordinary, [hit(BODY)], 512) == direct_prompt(ordinary, [hit(BODY)], 512)

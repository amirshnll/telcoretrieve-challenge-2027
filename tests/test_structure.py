from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.budget import guarded
from telco.runner import arguments
from telco.structure import structured


def hit(text: str) -> SearchResult:
    return SearchResult(text, 0, {}, "Rel-19/file")


def test_avoid_table_of_contents_and_match_the_exact_clause() -> None:
    q = ChallengeQuestion(
        "q",
        "In clause 5.2.3 which table specifies the resource limits?",
        {"A": "5.2.3-2", "B": "5.2.3-1"},
    )
    docs = [
        hit("| 5.2.3 | Required resource limits ..... | 37 |"),
        hit("## 5.2.30 Resource limits\nFor resource limits use Table 5.2.30-1."),
        hit(
            "## 5.2.3 Resource limits\nThe resource limits are specified in Table 5.2.3-2. See"
            " Annex B."
        ),
    ]
    p = arguments(["--output", "run", "--structured-budget", "100"]).builder(q, docs, 4096)
    assert "specified in Table 5.2.3-2" in p.input_prompt
    assert "5.2.30" not in p.input_prompt and "....." not in p.input_prompt


def test_project_a_unique_row_and_fallback_for_unrelated_questions() -> None:
    table = (
        "| Attribute | Type | Cardinality |\n| requestBody | JSON | 1 |\n| otherData | Binary |"
        " 0..1 |"
    )
    q = ChallengeQuestion(
        "q", "What is the cardinality of requestBody in Table 3.2-1?", {"A": "1", "B": "0..1"}
    )
    p = structured(100)(q, [hit(table)], 4096)
    context = p.input_prompt.split("Passages:\n")[1].split("\n\nQuestion: ")[0]
    assert "Cardinality: 1" in context and "otherData" not in context
    assert count_tokens(context) <= 100
    plain = ChallengeQuestion("p", "Verify transmission mode.", {})
    assert structured(150)(plain, [hit(table)], 4096) == guarded(150)(plain, [hit(table)], 4096)

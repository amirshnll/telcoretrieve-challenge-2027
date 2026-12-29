from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.context_report import unpack
from telco.ninth import Assisted, merge, passages, prompt
from telco.ranking import Profile


def hit(s: str, i: int = 1) -> SearchResult:
    return SearchResult(s, 0, {}, f"Rel-19/file::{i}")


def test_append_only_search_and_new_terms() -> None:
    baseline = [hit("Traffic has started.", i) for i in range(5)]
    extra = [baseline[0], *(hit(f"UE signal delay {i} ms.", i) for i in range(5, 11))]
    assert merge(baseline, extra) == baseline + extra[1:4]
    with pytest.raises(ValueError):
        merge(baseline, [SearchResult("Other", 0, {}, "bad")])
    search = Assisted(Mock(), Path("."), Profile(0.65, 5, 1.0))
    with patch("telco.ninth.Router") as before, patch("telco.ninth.RankedSearch") as more:
        before.return_value.return_value = baseline
        more.return_value.return_value = extra
        top = search("How long is the latency of the user equipment? (According to 3GPP TS 12.345)")
        assert top[:5] == baseline and len(top) == 8
        assert "delay" in more.return_value.call_args.args[0]
        assert "TS 12.345" in more.return_value.call_args.args[0]


def test_negation_frame_and_budget() -> None:
    q = ChallengeQuestion("q", "A subframe is not twenty milliseconds.", {})
    hits = [hit("The voice codec uses two 10 ms subframes per decision. Each frame lasts 20 ms.")]
    p = prompt(q, hits, 4096)
    assert q.question in p.input_prompt and "subframe = 10 ms" in p.input_prompt
    assert "FALSE" in p.input_prompt and "TRUE" in p.input_prompt
    assert unpack(p.input_prompt, q.question, 150).total == count_tokens(p.input_prompt)
    with pytest.raises(ValueError):
        prompt(q, hits, 3)


def test_keep_options_and_target_row() -> None:
    q = ChallengeQuestion(
        "q", "Which code for release is listed in Table 2?", {"A": "1010", "B": "1001"}
    )
    hits = [
        hit("Table 2: Codes\n| Message | Code |\n|---|---|\n| Release | 1010 |\n| Update | 1001 |")
    ]
    p = prompt(q, hits, 4096)
    assert all(v in p.input_prompt for v in ("A. 1010", "B. 1001", q.question))
    assert "Release | 1010" in p.input_prompt and "Update" not in p.input_prompt


def test_negation_exception_and_empty_input() -> None:
    q = ChallengeQuestion("id", "Can the UE send a report during emergency access?", {})
    hits = [hit("The UE can send a report. However, emergency access is excluded.")]
    assert "emergency access is excluded" in passages(q, hits)
    with pytest.raises(ValueError):
        passages(q, [])

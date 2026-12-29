from pathlib import Path

import pytest
from open_telco_rag.challenge.tokens import count_tokens

from telco.context_report import Entry, choose, measure, plot, unpack


def test_reject_prompt_drift_and_count_actual_evidence() -> None:
    prompt = "System\n\nPassages:\nhello world\n\nQuestion: Q?\n\nTRUE or FALSE."
    sample = unpack(prompt, "Q?", 2)
    assert sample.context == 2 and sample.total == count_tokens(prompt)
    assert sample.shell == unpack(prompt.replace("hello world", "other"), "Q?", 3).shell
    with pytest.raises(ValueError):
        unpack(prompt, "Q?", 1)
    with pytest.raises(ValueError):
        unpack(prompt, "Other?", 10)


def test_paired_statistics_and_guardrails(tmp_path: Path) -> None:
    old = [
        Entry("a", "mc", False, True, 100, 21, 1, True),
        Entry("b", "tf", True, False, 190, 94, 2, False),
    ]
    new = [
        Entry("a", "mc", False, True, 100, 21, 1, True),
        Entry("b", "tf", True, True, 143, 47, 2, True),
    ]
    result = measure(old, new)
    assert result.n == 2 and result.gained == 1 and result.lost == 0
    assert result.accuracy == 100 and result.delta_pp == 50 and result.tokens == 243
    assert result.mean_context == 34 and result.retained == 2 and result.multiple == 1
    assert result.max_context == 47
    assert result.score == pytest.approx(70 + 30 * 1700 / (1700 + 243))
    with pytest.raises(ValueError):
        measure(old, new[::-1])
    with pytest.raises(ValueError):
        measure(old, new[:1])
    base = measure(old, old)
    assert choose({0: base, 100: result, 150: result}) == 100
    assert choose({0: result, 100: base}) == 0
    plot({0: base, 100: result}, tmp_path / "test.png")
    assert (tmp_path / "test.png").stat().st_size > 1000


def test_cost_audit_uses_frozen_passages_and_no_predictions() -> None:
    from open_telco_rag.challenge.questions import ChallengeQuestion
    from open_telco_rag.types import SearchResult

    from telco.context_report import project_cost
    from telco.focus import direct_prompt

    q = ChallengeQuestion("q", "Which mode is required for RRC access?", {})
    hits = [SearchResult("The RRC access mode shall support X.", 0, {}, "Rel-19/file")]
    base = direct_prompt(q, hits, 4096)
    costs = project_cost(q, hits, base.input_prompt)
    assert costs["direct"].total == base.n_tokens
    assert len(costs) == 9
    for limit in (100, 150, 200, 250):
        for name in ("context", "guarded"):
            assert 0 < costs[f"{name}_{limit}"].context <= limit
    with pytest.raises(ValueError):
        project_cost(q, hits, base.input_prompt + " altered")

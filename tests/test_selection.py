import json
from pathlib import Path

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.adaptive import lean_prompt
from telco.focus import grounded_prompt
from telco.runner import arguments
from telco.selection import Observation, decide, policy


def test_decide_uses_tuning_families_then_cost() -> None:
    def data(mc: bool, tf: bool, n: int) -> list[Observation]:
        return [
            Observation("1", "mc", False, mc, n),
            Observation("2", "tf", False, tf, n),
            Observation("3", "mc", True, not mc, 1),
            Observation("4", "tf", True, not tf, 1),
        ]

    runs = {
        "grounded": data(True, True, 100),
        "lean": data(True, False, 60),
        "precise": data(False, True, 130),
    }
    choices, report = decide(runs)
    assert choices == {"mc": "lean", "tf": "grounded"}
    assert report["lean"]["check"]["mc"].correct == 0
    assert report["lean"]["all"]["tf"].tokens == 61
    with pytest.raises(ValueError):
        decide({"lean": runs["lean"], "grounded": runs["grounded"][:-1]})
    with pytest.raises(ValueError):
        decide({"lean": runs["lean"] * 2})


def test_dispatch_by_format_only(tmp_path: Path) -> None:
    file = tmp_path / "policy.json"
    rules = {"mc": "lean", "tf": "grounded"}
    file.write_text(json.dumps(rules))
    build = arguments(["--output", "run", "--policy", str(file)]).builder
    hits = [SearchResult("A requires B.", 0, {}, "Rel-19/file")]
    for options, expected in [({"A": "B", "B": "C"}, lean_prompt), ({}, grounded_prompt)]:
        q = ChallengeQuestion("q", "A requires B.", options)
        assert build(q, hits, 512) == expected(q, hits, 512)
    with pytest.raises(ValueError):
        policy({"tf": "bad", "mc": "lean"})


def test_trim_preserves_questions_options_and_verification() -> None:
    from open_telco_rag.challenge.tokens import count_tokens

    from telco.focus import trimmed_prompt

    hits = [SearchResult("A requires B.", 0, {}, "Rel-19/file")]
    assert arguments(["--output", "run", "--trimmed"]).builder is trimmed_prompt
    for options in ({"A": "B", "B": "C"}, {}):
        q = ChallengeQuestion("q", "A requires B.", options)
        original = grounded_prompt(q, hits, 512)
        short = trimmed_prompt(q, hits, 512)
        assert original.input_prompt.endswith(short.input_prompt)
        assert short.n_tokens == count_tokens(short.input_prompt) < original.n_tokens
        assert short.input_prompt.startswith("Passages:")
        assert policy({"mc": "trimmed", "tf": "trimmed"})(q, hits, 512) == short


def test_direct_prompt_keeps_scope_and_shortens_each_task() -> None:
    from telco.focus import direct_prompt

    hits = [SearchResult("A requires B.", 0, {}, "Rel-19/file")]
    assert arguments(["--output", "run", "--direct"]).builder is direct_prompt
    for options in ({"A": "B", "B": "C"}, {}):
        q = ChallengeQuestion("q", "A requires B.", options)
        original = grounded_prompt(q, hits, 512)
        short = direct_prompt(q, hits, 512)
        assert short.n_tokens < original.n_tokens
        assert short.input_prompt.rsplit("\n\n", 1)[0] == original.input_prompt.rsplit("\n\n", 1)[0]
        assert ("letter" if options else "FALSE") in short.input_prompt
        assert policy({"mc": "direct", "tf": "direct"})(q, hits, 512) == short

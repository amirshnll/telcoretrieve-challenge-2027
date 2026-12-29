from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.context_report import unpack
from telco.ranking import Profile
from telco.ten import Targeted, compress, policy


def test_selective_secondary_and_original_prefix() -> None:
    engine = Targeted(Mock(), Path("."), Profile(0.65, 5, 1.0))
    with patch("telco.ten.Router") as base, patch("telco.ten.Assisted") as extra:
        engine("What is the call type?")
        base.return_value.assert_called_once()
        extra.assert_not_called()
        engine("How often may the encoder change rate per frame?")
        extra.return_value.assert_called_once()


def test_preserve_negated_question_and_full_choices() -> None:
    hits = [SearchResult("**Access class:** a class of connected UEs.", 0, {}, "Rel-19/file::0")]
    q = ChallengeQuestion(
        "q",
        'The following description does not define "Access class": a class of connected UEs.',
        {},
    )
    p = policy(42)(q, hits, 4096)
    assert q.question in p.input_prompt and "FALSE" in p.input_prompt
    assert "invert" in p.input_prompt
    mc = ChallengeQuestion("q", "Which class?", {"A": "First", "B": "Second"})
    assert "B. Second" in policy(42)(mc, hits, 4096).input_prompt
    with pytest.raises(ValueError):
        policy(42)(q, hits, 3)
    with pytest.raises(ValueError):
        policy(0)


def test_do_not_drop_qualifier_or_units() -> None:
    q = ChallengeQuestion("q", "What is the minimum latency?", {})
    exception = "The minimum latency is 30 ms.\nHowever, the minimum is 45 ms for a congested link."
    assert compress(q, exception, 8) == exception
    sample = "The minimum latency is 30 ms.\nThe radio bearer is a carrier of data and signalling."
    assert "bearer" not in compress(q, sample, 10)
    hits = [
        SearchResult(
            "The encoder switches its bit rate every 20 ms speech frame.", 0, {}, "Rel-19/file::1"
        )
    ]
    claim = ChallengeQuestion("id", "The encoder can switch rate each frame.", {})
    p = policy(40)(claim, hits, 4096)
    assert "One frame" in p.input_prompt
    assert unpack(p.input_prompt, claim.question, 150).total == p.n_tokens

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.candidates import Branches
from telco.conditional import Router, conditional
from telco.ranking import Profile
from telco.reconcile import Snapshot, classify, verify_prompt


def test_count_route_and_fallback() -> None:
    base = Mock()
    router = Router(base, Path("."), Profile(0.65, 5, 1.0))
    with patch("telco.conditional.RankedSearch") as old, patch("telco.conditional.Search") as new:
        router("What is the exact ID?")
        router("Which delay applies as specified in clause 4.2?")
        router("What latency applies to the user equipment?")
        router("Which row in Table 4.2-1?")
        assert old.call_count == 2 and new.call_count == 2
    with patch("telco.eighth.Branches.search", return_value=None):
        assert router("Describe latency") == base.return_value


def test_expanded_search_reranks_original_and_returns_five() -> None:
    base = Mock()
    docs = [
        SearchResult(f"UE radio delay number {i}", 0, {"rerank_score": float(i)}, f"Rel-19/{i}")
        for i in range(12)
    ]
    base.reranker.rerank.side_effect = lambda query, hits, top_k: hits
    router = Router(base, Path("."), Profile(0.65, 5, 1.0))
    q = "What is the user equipment latency?"
    with patch("telco.eighth.Branches.search", return_value=Branches(q, docs, docs)) as branch:
        result = router(q)
        assert "delay" in branch.call_args.args[2]
        assert base.reranker.rerank.call_args.args[0] == q
        assert base.reranker.rerank.call_args.kwargs["top_k"] == 8
        assert len(result) == 5 and result[0].doc_id == "Rel-19/7"


def test_rebuild_detects_prompt_drift() -> None:
    q = ChallengeQuestion("q", "The time is 2 seconds.", {})
    hits = [SearchResult("The time is 2000 ms.", 0, {}, "Rel-19/x")]
    p = conditional(q, hits, 4096)
    row = Snapshot("q", ["Rel-19/x"], ["The time is 2000 ms."], p.input_prompt, "TRUE")
    assert verify_prompt(q, row, conditional) <= 150
    assert classify(row, row) == "unchanged"
    drift = Snapshot("q", row.ids, row.texts, p.input_prompt + "extra", "FALSE")
    with pytest.raises(ValueError):
        verify_prompt(q, drift, conditional)
    assert classify(row, drift) == "prompt_only"
    changed = Snapshot("q", ["Rel-19/y"], ["Other"], "other", "TRUE")
    assert classify(row, changed) == "retrieval_and_prompt"

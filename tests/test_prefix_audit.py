from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.balanced import prompt
from telco.conditional import conditional
from telco.diagnose import Dataset
from telco.prefix_audit import Prefix, audit_pair, tags
from telco.reconcile import Snapshot


def test_audit_prefix_ignores_scores_but_detects_content_change() -> None:
    a = Snapshot("1", ["a", "b"], ["text", "context"], "old", "B")
    b = Snapshot("1", ["a", "b", "c"], ["text", "context", "example"], "new", "A")
    assert Prefix.check(a, b) == Prefix(True, 1, True, True)
    assert not Prefix.check(replace(a, texts=["text", "changed"]), b).preserved
    assert not Prefix.check(replace(a, ids=["b", "a"]), b).preserved
    for bad in [replace(b, key="2"), replace(b, texts=[]), replace(b, ids=["a", "b", "b"])]:
        with pytest.raises(ValueError):
            Prefix.check(a, bad)


def test_diagnostics_use_fixed_denominators() -> None:
    assert {"frames", "multiple_quantities", "comparison"} <= tags(
        "Each subframe lasts at least 1 ms.", "A frame lasts 10 ms and contains ten 1 ms subframes."
    )
    assert "negation" in tags("The UE must not signal.", "")
    assert "negation" not in tags("There are at most 5 units.", "")
    assert "multiple_quantities" not in tags("Is this 20 ms?", "The delay is 20 ms, or 0.02 s.")
    assert "tables" in tags("In Table 3.2, which value?", "")


def test_unlabelled_audit_tracks_changes_without_creating_labels() -> None:
    q = ChallengeQuestion("q", "When is the frame sent?", {"A": "Before", "B": "After"})
    text = "The device sends the frame before the connection is established."
    hit = SearchResult(text, 0, {}, "Rel-19/file::1")
    a, b = [
        Snapshot("q", [hit.doc_id], [text], f(q, [hit], 4096).input_prompt, answer)
        for f, answer in ((conditional, "A"), (prompt, "B"))
    ]
    data = Dataset(Path("input"), [q], {}, {}, {})
    with (
        patch("telco.prefix_audit.audit", return_value={"tokens": 30}),
        patch.object(Snapshot, "load", side_effect=[[a], [b]]),
    ):
        result = audit_pair(data, Path("left"), Path("right"))
    assert (
        result["answer_changes"] == 1
        and result["reference_labels"] == 0
        and result["prefix_mismatch"] == 0
    )

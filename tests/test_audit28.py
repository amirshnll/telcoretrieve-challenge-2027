from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.audit28 import preservation
from telco.reconcile import Snapshot


def test_preservation_is_about_passage_body_and_exact_retrieval() -> None:
    q = Question("q", "Claim", {})
    a = Snapshot("q", ["doc"], ["text"], "Passages:\ntext\n\nQuestion: Claim\nTRUE?", "TRUE")
    b = replace(a, prompt="text\n\nClaim\nTRUE?")
    assert preservation(q, a, b, "compact") == "same"
    c = replace(b, prompt="new\n\nClaim\nTRUE?")
    assert preservation(q, a, c, "rows") == "replaced"
    for row in (replace(b, texts=["bad"]), replace(b, ids=["other"]), replace(b, key="x"), c):
        with pytest.raises(ValueError):
            preservation(q, a, row, "compact")
    with pytest.raises(ValueError):
        preservation(q, a, b, "parent")


def test_pair_proof_requires_both_exact_row_associations() -> None:
    from telco.audit28 import support
    from telco.synthesis import Fact

    f = Fact("d", "23.501", "pair", 'rows "Beta" and "Alpha" in "Rx"', "34 / 12", "source")
    assert support(f, "Rx\nBeta: 34\nAlpha: 12") == "bound"
    assert support(f, "Rx\nBeta: 12\nAlpha: 34") == "other"
    assert support(f, "Rx (Beta, Alpha): 34 / 12") == "bound"
    assert support(f, "source") == "full"

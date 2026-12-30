import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Q

from telco.style22 import rephrase


def test_rewrite() -> None:
    suffix = " (according to 3GPP Rel-19, TS 23.501)"
    items = [
        "If active, the SMF has to send a request.",
        "If active, the SMF has to not send a request.",
        "Which value applies here? The duration is ….",
        "The table lists Yes / No for X and Y respectively under A.",
    ]
    for stem in items:
        q = Q("q", stem + suffix, {})
        other = rephrase(q)
        assert other.id == q.id and other.question != q.question
        assert other.options == q.options and other.question.endswith(suffix)
        assert (" not " in other.question) == (" not " in q.question)
    with pytest.raises(ValueError):
        rephrase(Q("q", "No reference", {}))

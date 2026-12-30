from dataclasses import replace

import pytest
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.types import SearchResult

from telco.capture27 import record, validate


def test_capture_round_trip_rejects_reordered_questions_and_evidence() -> None:
    q = Question("1", "Which entity?", {"A": "AMF", "B": "SMF"})
    hit = SearchResult("first", 0.0, {}, "Rel-19/23_series/23501-j00.md::otel-0.6b::2")
    obj = record(q, [hit])
    validate(q, obj, [hit])
    with pytest.raises(ValueError):
        validate(replace(q, question="Different"), obj, [hit])
    with pytest.raises(ValueError):
        validate(q, obj, [replace(hit, text="changed")])
    with pytest.raises(ValueError):
        record(q, [])

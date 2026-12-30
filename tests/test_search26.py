from dataclasses import replace

import pytest
from open_telco_rag.types import SearchResult

from telco.candidates import Branches
from telco.rank26 import Ranking
from telco.search26 import evaluate, scoped, shortlist
from telco.signals26 import Need


def test_scope_does_not_mix_parts_or_releases() -> None:
    need = Need.parse("According to TS 38.101-1 what is the timer?")
    doc = "Rel-19/38_series/38101-1.md::otel-0.6b::12"
    hit = SearchResult("test", 0.1, {}, doc)
    hits = [hit, replace(hit, doc_id=doc.replace("-1.", "-2."))]
    b = scoped(need, hits, hits)
    assert b.dense == b.sparse == [hit]
    with pytest.raises(ValueError):
        scoped(need, [], hits[1:])


def test_union_is_scored_once_and_sliced_by_mode() -> None:
    need = Need.parse("What is in clause 4.1?")
    hits = [SearchResult(str(i), 0.0, {}, str(i)) for i in range(16)]
    r = shortlist(need, Branches(need.stem, hits, hits))
    assert isinstance(r, Ranking)
    scores = {str(i): float(i) / 16 for i in range(16)}
    result, info = evaluate(r, "fixed_depth", scores)
    assert len(result) == 5 and info.depth == info.count == 5
    assert result[0].doc == "4"
    assert evaluate(r, "balanced", scores)[1].count == 15
    with pytest.raises(ValueError):
        evaluate(r, "balanced", {})

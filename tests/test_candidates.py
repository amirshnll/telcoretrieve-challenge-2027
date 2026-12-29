from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from open_telco_rag.types import SearchResult

from telco.candidates import Branches, Reference, collect, fuse
from telco.retrieval import HybridSearch


def hit(key: str) -> SearchResult:
    return SearchResult("Body " + key, 0, {}, "Rel-19/" + key)


def test_primary_reference_and_structural_identifiers() -> None:
    q = Reference.parse(
        "According to 3GPP TS 38.101‑4, clause 5.2.2.2.7, Table 5.2.2.2.7-3, see TS 23.501"
    )
    assert q.citation and q.citation.where() == {"filename": "38101-4.md"}
    assert q.anchors == ("5.2.2.2.7", "5.2.2.2.7-3")
    q = Reference.parse(
        "What is in TS 23.501? (According to 3GPP TR 23.700-32 v19.1.0, subclause A.2.1)"
    )
    assert q.citation and q.citation.part == "-32"
    assert q.anchors == ("a.2.1",) and "What is in TS 23.501?" in q.stem
    assert "A.2.1" in q.stem
    assert Reference.parse("SNR -9.5 dB at 38.101 MHz").citation is None
    assert Reference.parse("How? (According to 3GPP TS 23.501)").stem == "How?"


def test_fusion_limits_and_ties() -> None:
    pair = Branches("query", [hit("a"), hit("shared")], [hit("b"), hit("shared")])
    assert [h.doc_id for h in fuse(pair, 0.5, 2)] == ["Rel-19/shared", "Rel-19/a"]
    assert fuse(pair, 0.2, 2)[1].doc_id == "Rel-19/b"
    assert fuse(pair, 1, 1)[0].doc_id == "Rel-19/a"
    assert fuse(pair, 0, 1)[0].doc_id == "Rel-19/b"
    for weight, k in ((-1, 2), (1.2, 2), (0.5, 0)):
        with pytest.raises(ValueError):
            fuse(pair, weight, k)


def test_collection_records_all_unique_cross_encoder_scores() -> None:
    base = Mock(spec=HybridSearch)
    base.store = Mock()
    base.embedder = Mock()
    base.reranker = Mock()
    base.store.search.return_value = [hit("a"), hit("shared")]

    def rerank(query: str, items: list[SearchResult], top_k: int) -> list[SearchResult]:
        assert top_k == 3 and query == "Why?"
        for index, h in enumerate(items):
            h.metadata["rerank_score"] = index / 4
        return items[::-1]

    base.reranker.rerank.side_effect = rerank
    with (
        patch("telco.candidates.Standard.sparse", return_value=[hit("b"), hit("shared")]),
        patch("telco.candidates.embed_query", return_value=[0.1]),
    ):
        pair = Branches.search(base, Path("."), "Why? (According to 3GPP TS 23.501)")
        result = collect(base, pair)
        assert len(result) == 3 and result[0].score == 0.5
        assert {x.dense for x in result} == {0, 1, 2}
        assert {x.sparse for x in result} == {0, 1, 2}
        assert base.reranker.rerank.call_count == 1
    assert Branches.search(base, Path("."), "General?") is None

from pathlib import Path
from unittest.mock import patch

import pytest
from open_telco_rag.types import SearchResult

from telco.retrieval import Hardware, HybridSearch, build_search


def test_devices() -> None:
    assert Hardware.select(2) == Hardware("cuda:0", "cuda:1")
    assert Hardware.select(1) == Hardware("cuda:0", "cuda:0")
    with pytest.raises(RuntimeError):
        Hardware.select(0)


def test_reference_profile() -> None:
    with patch("telco.retrieval.execute_retrieval") as retrieve:
        retrieve.return_value = [SearchResult("text", 0, {}, "Rel-19/a")]
        search = HybridSearch(object(), object(), object())
        assert search("query")[0].text == "text"
        kwargs = retrieve.call_args.kwargs
        assert kwargs["top_k"] == 10
        assert kwargs["rerank_top_k"] == 5
        assert kwargs["search_method"] == "hybrid"
        for invalid in ([], [SearchResult("text", 0, {}, "Rel-18/a")]):
            retrieve.return_value = invalid
            with pytest.raises(ValueError):
                search("query")


def test_official_index() -> None:
    with pytest.raises(FileNotFoundError):
        build_search(Path("absent"), Hardware.select(1))
    search = build_search(Path("../data"), Hardware.select(2))
    hits = search("Which consumer uses Npanf_ResolveRemoteUserId according to TS 33.503?")
    assert len(hits) == 5
    assert all(0 <= hit.metadata["rerank_score"] <= 1 for hit in hits)
    assert any("Npanf" in hit.text for hit in hits)

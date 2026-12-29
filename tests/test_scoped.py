import sqlite3
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from open_telco_rag.types import SearchResult

from telco.retrieval import HybridSearch
from telco.scoped import Citation, ScopedSearch, Standard


def test_citation() -> None:
    assert Citation.parse("No spec here") is None
    assert Citation.parse("TS 29.200 references TS 38.101-4 v19.2.0") == Citation("38.101", "-4")
    assert Citation("38.101", "-4").where() == {"filename": "38101-4.md"}
    assert Citation("23.501", "").where() == {"spec_number": "23.501"}


def test_keyword_ranking(tmp_path: Path) -> None:
    path = tmp_path / "chroma.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("create table embeddings(id integer,embedding_id text)")
        db.execute("create table embedding_metadata(id integer,key text,string_value text)")
        for i, (name, body) in enumerate(
            [
                ("38101-4.md", "handover"),
                ("38101-4.md", "radio"),
                ("38101-3.md", "handover handover"),
            ]
        ):
            db.execute("insert into embeddings values (?,?)", (i, f"Rel-19/{i}"))
            db.executemany(
                "insert into embedding_metadata values (?,?,?)",
                [(i, "filename", name), (i, "chroma:document", body)],
            )
    s = Standard(path, Citation("38.101", "-4"))
    assert [h.doc_id for h in s.sparse("HandOver?")] == ["Rel-19/0"]
    assert s.sparse("!!!") == []
    with pytest.raises(FileNotFoundError):
        Standard(tmp_path / "missing", Citation("33.503", "")).sparse("security")


def test_scope_and_fallback() -> None:
    baseline = Mock(spec=HybridSearch)
    baseline.store = Mock()
    baseline.embedder = Mock()
    baseline.reranker = Mock()
    search = ScopedSearch(baseline, Path("."))
    assert search("general") == baseline.return_value
    item = SearchResult("text", 0, {}, "Rel-19/key")
    with (
        patch("telco.scoped.Standard.sparse", return_value=[item]),
        patch("telco.scoped.embed_query", return_value=[0.1]),
    ):
        baseline.store.search.return_value = [item]
        baseline.reranker.rerank.return_value = [item]
        assert search("TS 38.101-4?") == [item]
        assert baseline.store.search.call_args.kwargs["where"] == {"filename": "38101-4.md"}
        assert len(baseline.reranker.rerank.call_args.args[1]) == 1
    with (
        patch("telco.scoped.Standard.sparse", return_value=[]),
        patch("telco.scoped.embed_query", return_value=[0.1]),
    ):
        baseline.store.search.return_value = []
        assert search("TS 00.000") == baseline.return_value

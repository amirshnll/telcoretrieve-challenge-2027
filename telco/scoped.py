import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from open_telco_rag.core.retrieval import reciprocal_rank_fusion
from open_telco_rag.embedders.calls import embed_query
from open_telco_rag.types import SearchResult

from telco.compression import SPEC, terms
from telco.retrieval import HybridSearch


@dataclass(frozen=True)
class Citation:
    number: str
    part: str

    @classmethod
    def parse(cls, query: str) -> Self | None:
        matches = SPEC.findall(query)
        return cls(*matches[-1]) if matches else None

    def where(self) -> dict[str, str]:
        if self.part:
            return {"filename": self.number.replace(".", "") + self.part + ".md"}
        return {"spec_number": self.number}


@dataclass(frozen=True)
class Standard:
    path: Path
    citation: Citation

    def sparse(self, query: str) -> list[SearchResult]:
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        keywords = sorted(terms(query))
        if not keywords:
            return []
        statement = """SELECT e.embedding_id, body.string_value
            FROM embedding_metadata AS m
            CROSS JOIN embeddings AS e ON e.id=m.id
            CROSS JOIN embedding_metadata AS body ON body.id=m.id
            WHERE m.key=? AND m.string_value=? AND body.key='chroma:document'
            AND e.embedding_id LIKE 'Rel-19/%' ORDER BY e.id"""
        field, value = next(iter(self.citation.where().items()))
        with (
            closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as source,
            closing(sqlite3.connect(":memory:")) as index,
        ):
            index.execute("CREATE VIRTUAL TABLE docs USING fts5(doc_id UNINDEXED, body)")
            index.executemany(
                "INSERT INTO docs VALUES (?,?)", source.execute(statement, (field, value))
            )
            expression = " OR ".join(f'"{word}"' for word in keywords)
            rows = index.execute(
                "SELECT doc_id,body FROM docs WHERE docs MATCH ? ORDER BY rank, rowid LIMIT 20",
                (expression,),
            )
            meta = {"spec_number": self.citation.number, **self.citation.where()}
            return [SearchResult(text, 0.0, meta.copy(), key) for key, text in rows]


@dataclass(frozen=True)
class ScopedSearch:
    base: HybridSearch
    path: Path

    def __call__(self, query: str) -> list[SearchResult]:
        citation = Citation.parse(query)
        if not citation:
            return self.base(query)
        stem = re.split(r"\s*\(according to 3GPP", query, flags=re.IGNORECASE)[0].strip() or query
        sparse = Standard(self.path, citation).sparse(stem)
        dense = self.base.store.search(
            embed_query(self.base.embedder, stem), n_results=20, where=citation.where()
        )
        fused = reciprocal_rank_fusion(dense, sparse)
        if not fused:
            return self.base(query)
        if any(not hit.doc_id.startswith("Rel-19/") for hit in fused):
            raise ValueError("Non Release 19 result")
        hits: list[SearchResult] = self.base.reranker.rerank(stem, fused, top_k=5)
        return hits

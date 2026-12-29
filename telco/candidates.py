import argparse
import json
import re
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Self

import torch
from open_telco_rag.challenge.questions import load_questions
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.embedders.calls import embed_query
from open_telco_rag.types import SearchResult

from telco.monitor import Monitor
from telco.retrieval import Hardware, HybridSearch, build_search
from telco.scoped import Citation, Standard

SPEC_ID = re.compile(r"\b(?:TS|TR)\s*(\d{2})\s*\.\s*(\d{3})(?:\s*-\s*(\d+))?(?!\d)", re.IGNORECASE)
ANCHOR = re.compile(
    r"\b(?:subclause|clause|section|table|figure|annex)\s+([A-Z]|"
    r"\d+)(?:\.[\dA-Z]+)*(?:-[\dA-Z]+)?\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Reference:
    stem: str
    citation: Citation | None
    anchors: tuple[str, ...]

    @classmethod
    def parse(cls, question: str) -> Self:
        text = re.sub(r"[\u2010-\u2015\u2212]", "-", question)
        matches = list(SPEC_ID.finditer(text))
        if not matches:
            return cls(text, None, cls.identifiers(text))
        explicit = [
            m
            for m in matches
            if re.search(
                r"\b(?:according to|as per|based on|specified in)\s+(?:3GPP\s+)?$",
                text[: m.start()],
                re.IGNORECASE,
            )
        ]
        m = (explicit or matches)[-1]
        citation = Citation(f"{m[1]}.{m[2]}", "-" + m[3] if m[3] else "")
        suffix = re.search(
            r"\s*\((?:according to|as per)\s+(?:3GPP\s+)?(?:TS|TR)[^()]*\)\s*[.?]?\s*$",
            text,
            re.IGNORECASE,
        )
        stem = text
        if suffix and suffix.start() < m.start():
            extra = " ".join(x.group() for x in ANCHOR.finditer(suffix.group()))
            stem = (text[: suffix.start()].strip() + " " + extra).strip() or text
        return cls(stem, citation, cls.identifiers(text))

    @staticmethod
    def identifiers(text: str) -> tuple[str, ...]:
        return tuple(dict.fromkeys(m.group().split()[-1].lower() for m in ANCHOR.finditer(text)))


@dataclass(frozen=True)
class Branches:
    stem: str
    dense: list[SearchResult]
    sparse: list[SearchResult]

    @classmethod
    def search(cls, base: HybridSearch, db: Path, query: str) -> Self | None:
        ref = Reference.parse(query)
        if not ref.citation:
            return None
        sparse = Standard(db, ref.citation).sparse(ref.stem)
        dense = base.store.search(
            embed_query(base.embedder, ref.stem), n_results=20, where=ref.citation.where()
        )
        if not (dense or sparse):
            return None
        if any(not hit.doc_id.startswith("Rel-19/") for hit in dense + sparse):
            raise ValueError("Unexpected release")
        return cls(ref.stem, dense, sparse)


@dataclass(frozen=True)
class Candidate:
    doc: str
    text: str
    dense: int
    sparse: int
    score: float

    def rrf(self, weight: float) -> float:
        return (weight / (60 + self.dense) if self.dense else 0) + (
            (1 - weight) / (60 + self.sparse) if self.sparse else 0
        )


def pool(branches: Branches) -> list[Candidate]:
    dense = {h.doc_id: i for i, h in enumerate(branches.dense, 1)}
    sparse = {h.doc_id: i for i, h in enumerate(branches.sparse, 1)}
    bodies = {h.doc_id: h.text for h in branches.dense + branches.sparse}
    return [
        Candidate(doc, body, dense.get(doc, 0), sparse.get(doc, 0), 0.0)
        for doc, body in bodies.items()
    ]


def fuse(branches: Branches, weight: float, limit: int) -> list[SearchResult]:
    if not 0 <= weight <= 1 or limit < 1:
        raise ValueError("Invalid fusion configuration")
    hits = {h.doc_id: h for h in branches.dense + branches.sparse}
    order = sorted(pool(branches), key=lambda c: -c.rrf(weight))
    return [hits[c.doc] for c in order if c.rrf(weight) > 0][:limit]


def collect(base: HybridSearch, branches: Branches | None) -> list[Candidate]:
    if branches is None:
        raise ValueError("The development sweep requires cited questions")
    entries = {c.doc: c for c in pool(branches)}
    hits = fuse(branches, 0.5, len(entries))
    ranked = base.reranker.rerank(branches.stem, hits, top_k=len(hits))
    return [
        Candidate(
            h.doc_id,
            h.text,
            entries[h.doc_id].dense,
            entries[h.doc_id].sparse,
            float(h.metadata["rerank_score"]),
        )
        for h in ranked
    ]


def capture(source: Path, out: Path) -> None:
    out.mkdir()
    set_all_seeds(1234)
    data = Path("../data")
    digest = sha256(source.read_bytes()).hexdigest()
    with Monitor(out), (out / "pool.jsonl").open("x") as log:
        base = build_search(data, Hardware.select(torch.cuda.device_count()))
        for i, q in enumerate(load_questions(source), 1):
            branches = Branches.search(base, data / "db/chroma.sqlite3", q.question)
            hits = collect(base, branches)
            print(
                json.dumps({"id": q.id, "sha256": digest, "hits": [asdict(h) for h in hits]}),
                file=log,
                flush=True,
            )
            print(i, q.id, len(hits), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    capture(args.source, args.out)

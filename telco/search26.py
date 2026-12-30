import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter

from open_telco_rag.embedders.calls import embed_query
from open_telco_rag.types import SearchResult

from telco.candidates import Branches, Candidate, pool
from telco.diagnose import DATABASE
from telco.rank26 import Ranking, plan
from telco.retrieval import Hardware, build_search
from telco.runner import DATA
from telco.scoped import Standard
from telco.signals26 import Need


@dataclass(frozen=True)
class Stats:
    weight: float
    depth: int
    count: int
    conflicting_docs: int
    heading: bool
    rows: int
    numeric: bool


def scoped(need: Need, dense: list[SearchResult], sparse: list[SearchResult]) -> Branches:
    a, b = ([x for x in group if need.accepts(x.doc_id)] for group in (dense, sparse))
    if not (a or b):
        raise ValueError(f"No matching document for {need.citation}")
    return Branches(need.stem, a, b)


def shortlist(need: Need, branches: Branches) -> Ranking:
    return Ranking(need, pool(branches))


def evaluate(rank: Ranking, mode: str, scores: dict[str, float]) -> tuple[list[Candidate], Stats]:
    entries = rank.shortlist(mode)
    if any(c.doc not in scores or not isfinite(scores[c.doc]) for c in entries):
        raise ValueError("Missing or invalid reranker score")
    selected = rank.finish([replace(c, score=scores[c.doc]) for c in entries], mode)
    features = [rank.features[c.doc] for c in selected]
    config = plan(rank.need, rank.entries, mode)
    return selected, Stats(
        config.weight,
        config.depth,
        len(entries),
        len(rank.conflicts(entries)),
        any(f.heading for f in features),
        max(f.rows for f in features),
        any(f.numeric for f in features),
    )


class Engine:
    def __init__(self) -> None:
        self.base = build_search(DATA, Hardware.select(1), reserve_generator=True)

    def retrieve(
        self, query: str, modes: tuple[str, ...]
    ) -> tuple[Ranking, dict[str, float], dict[str, SearchResult]]:
        need = Need.parse(query)
        if need.citation:
            dense = self.base.store.search(
                embed_query(self.base.embedder, need.stem),
                n_results=20,
                where=need.citation.where(),
            )
            sparse = Standard(DATABASE, need.citation).sparse(need.stem)
            branches = scoped(need, dense, sparse)
        else:
            branches = scoped(need, self.base(query), [])
        rank = shortlist(need, branches)
        hits = {h.doc_id: h for h in branches.dense + branches.sparse}
        ids = dict.fromkeys(c.doc for mode in modes for c in rank.shortlist(mode))
        reranked = self.base.reranker.rerank(need.stem, [hits[k] for k in ids], top_k=len(ids))
        scores = {h.doc_id: float(h.metadata["rerank_score"]) for h in reranked}
        if scores.keys() != ids.keys():
            raise ValueError("Changed reranker input set")
        return rank, scores, hits


@dataclass(frozen=True)
class Search:
    engine: Engine
    mode: str
    log: Path

    def __call__(self, query: str) -> list[SearchResult]:
        start = perf_counter()
        rank, scores, hits = self.engine.retrieve(query, (self.mode,))
        selected, info = evaluate(rank, self.mode, scores)
        record = dict(
            asdict(info), query=sha256(query.encode()).hexdigest(), seconds=perf_counter() - start
        )
        with self.log.open("a") as out:
            print(json.dumps(record), file=out)
        return [hits[c.doc] for c in selected]

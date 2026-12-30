from collections import defaultdict
from dataclasses import dataclass, replace

from open_telco_rag.types import SearchResult

from telco.ranking import Signals
from telco.signals26 import Need, inspect
from telco.trial21 import Search


@dataclass(frozen=True)
class Choice:
    hits: list[SearchResult]
    reason: str


def combine(query: str, old: list[SearchResult], new: list[SearchResult]) -> Choice:
    need = Need.parse(query)
    if not old or not new:
        raise ValueError("Missing branch")
    known: dict[str, str] = {}
    for h in old + new:
        if not need.accepts(h.doc_id) or known.setdefault(h.doc_id, h.text) != h.text:
            raise ValueError("Source mismatch")
    if len({h.doc_id for h in old}) != len(old):
        raise ValueError("Duplicate parent evidence")
    features = {doc: inspect(need, text) for doc, text in known.items()}
    groups: dict[str, set[str]] = defaultdict(set)
    for f in features.values():
        for key, value in f.facts:
            groups[key].add(value)
    if any(len(values) > 1 for values in groups.values()):
        return Choice(old, "conflict")
    signal = replace(Signals.parse(need.stem), numbers=set(), anchors=(), table=False)

    def strength(h: SearchResult) -> float:
        f = features[h.doc_id]
        quality = signal.score(h.text)
        if need.anchors and not f.anchors:
            return 0
        if f.rows >= 2 or f.numeric or f.facts and not f.rows:
            return 3 + min(quality, 1)
        if f.heading:
            return 2 + min(quality, 1)
        if f.rows or f.anchors:
            return 1 + min(quality, 1)
        return min(quality, 1) if len(signal.words) >= 5 else 0

    best = max(new, key=strength)
    if strength(best) < 0.70 or strength(best) < max(map(strength, old[:5])) + 0.15:
        return Choice(old, "parent")
    if any(x.text == best.text and x.doc_id != best.doc_id for x in old):
        return Choice(old, "duplicate")
    return Choice([best, *(h for h in old if h.doc_id != best.doc_id)], "promoted")


@dataclass(frozen=True)
class Fusion:
    parent: Search
    extra: Search

    def __call__(self, query: str) -> list[SearchResult]:
        old = self.parent(query)
        need = Need.parse(query)
        if not need.citation:
            return old
        return combine(query, old, self.extra(query)).hits

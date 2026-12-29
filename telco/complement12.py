import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.adaptive12 import Router
from telco.candidates import Reference
from telco.evidence11 import get_part, parts
from telco.ninth import merge
from telco.polarity import MODAL, QUOTED, bind, emit
from telco.scoped import Standard
from telco.spans import cells

Search = Callable[[str], list[SearchResult]]


def complete(stem: str, hits: list[SearchResult], lookup: Search) -> list[SearchResult]:
    pieces = parts(stem)
    if not pieces and "____" in stem and not bind(stem, [h.text for h in hits]):
        gaps = [x for x in QUOTED.findall(stem) if "____" in x]
        if len(gaps) == 1:
            candidates = lookup(gaps[0])
            return merge(hits, [h for h in candidates if bind(stem, [h.text])])
    for part in pieces:
        if not get_part(part, hits):
            hits = merge(hits, [h for h in lookup(part) if get_part(part, [h])])
    return hits


@dataclass(frozen=True)
class Supplement:
    source: Search
    path: Path

    def __call__(self, q: str) -> list[SearchResult]:
        hits = self.source(q)
        ref = Reference.parse(q)
        if not ref.citation or not (parts(ref.stem) or "____" in ref.stem):
            return hits
        return complete(ref.stem, hits, Standard(self.path, ref.citation).sparse)


def align(piece: str, source: str) -> tuple[str, str] | None:
    if "____" in piece:
        quoted = [x for x in QUOTED.findall(piece) if MODAL.fullmatch(x)]
        found = MODAL.findall(bind(piece, [source]))
        if len(quoted) == len(found) == 1:
            return found[0], quoted[0]
        return None
    match = re.search(r'"([^"]+)", column "([^"]+)" reads "([^"]+)"', piece)
    lines = source.splitlines()
    if not match or len(lines) < 2:
        return None
    header, row = map(cells, lines[-2:])
    if len(header) != len(row) or not row or row[0] != match[1] or header.count(match[2]) != 1:
        return None
    value = row[header.index(match[2])]
    return (value, match[3]) if value else None


class Specialist(Router):
    def choose(
        self, q: ChallengeQuestion, hits: list[SearchResult], cap: int
    ) -> tuple[str, Prompt]:
        route, prior = super().choose(q, hits, cap)
        if route != "pair" or q.options:
            return route, prior
        pieces = parts(Reference.parse(q.question).stem)
        sources = [get_part(p, hits) for p in pieces]
        pairs = [align(p, text) for p, text in zip(pieces, sources, strict=True)]
        if len(pairs) != 2 or not pairs[0] or not pairs[1]:
            return route, prior
        task = "\n".join(
            f"Source {i}: {a}. Claim {i}: {b}." for i, (a, b) in enumerate((pairs[0], pairs[1]), 1)
        )
        task += "\nDo BOTH pairs match exactly? Any mismatch means FALSE. TRUE or FALSE?"
        return "aligned", emit(q, "\n".join(sources), task, cap)

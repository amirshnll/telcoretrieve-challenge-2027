import re
from dataclasses import dataclass
from pathlib import Path

from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.candidates import Reference
from telco.conditional import Router
from telco.ninth import Assisted, merge
from telco.polarity import QUOTED, bind
from telco.ranking import Profile
from telco.relations import secondary, table
from telco.retrieval import HybridSearch
from telco.rowmatch import resolve
from telco.scoped import Standard
from telco.tabular import TABLE

ANCHOR = re.compile(
    r"\b(?:table|(?:sub)?clause|section)\s+(?:[A-Z]|\d+)(?:\.\d+)*(?:-\d+)?\b(?![.-]\w)",
    re.IGNORECASE,
)


def parts(stem: str) -> list[str]:
    outside = QUOTED.sub(lambda m: " " * len(m[0]), stem)
    anchors = list(ANCHOR.finditer(outside))
    if len(anchors) != 2 or anchors[0][0].lower() == anchors[1][0].lower():
        return []
    first, second = anchors
    if not re.search(
        r"\b(?:and|or|versus|with)\s*$|[,;]\s*$",
        outside[first.end():second.start()],
        re.IGNORECASE,
    ):
        return []
    return [stem[first.start():second.start()].strip(), stem[second.start():]]


def include(fragment: str, texts: list[str]) -> bool:
    return bool(fragment) and any(fragment in t for t in texts)


def narrow(stem: str) -> bool:
    if secondary(stem):
        return False
    return bool(re.search(r"____|\[value\]", stem) or len(QUOTED.findall(stem)) >= 2 or parts(stem))


def combine(first: list[SearchResult], extra: list[SearchResult]) -> list[SearchResult]:
    return merge(first, extra)


def linked(stem: str, hits: list[SearchResult]) -> str:
    if not TABLE.search(stem):
        return ""
    sources = {h.doc_id.split("::")[0] for h in hits}
    choices = set()
    for doc in sorted(sources):
        same = [h for h in hits if h.doc_id.split("::")[0] == doc]
        base = resolve(stem, same)
        if not base:
            continue
        row = base.splitlines()[-1]
        ids = [m[0] for m in ANCHOR.finditer(row) if TABLE.fullmatch(m[0])]
        if len(ids) != 1:
            continue
        joined = table(stem, same)
        if joined.startswith(base + "\n") and ids[0].lower() in joined[len(base):].lower():
            choices.add(joined)
    return next(iter(choices)) if len(choices) == 1 else ""


def get_part(piece: str, hits: list[SearchResult]) -> str:
    if TABLE.search(piece):
        return resolve(piece, hits)
    return bind(piece, [h.text for h in hits])


def joint(stem: str, hits: list[SearchResult]) -> str:
    pieces = parts(stem)
    if not pieces:
        return ""
    values = [get_part(p, hits) for p in pieces]
    if not all(values) or values[0] == values[1]:
        return ""
    text = "\n".join(values)
    return text if count_tokens(text) <= 150 else ""


@dataclass(frozen=True)
class Lean:
    base: HybridSearch
    path: Path
    profile: Profile

    def __call__(self, q: str) -> list[SearchResult]:
        stem = Reference.parse(q).stem
        factory = Router if narrow(stem) else Assisted
        return factory(self.base, self.path, self.profile)(q)


@dataclass(frozen=True)
class SplitSearch:
    base: HybridSearch
    path: Path
    profile: Profile

    def __call__(self, q: str) -> list[SearchResult]:
        ref = Reference.parse(q)
        hits = Lean(self.base, self.path, self.profile)(q)
        if not ref.citation:
            return hits
        db = Standard(self.path, ref.citation)
        for part in parts(ref.stem):
            if get_part(part, hits):
                continue
            extra = db.sparse(part)
            anchors = [h for h in extra if get_part(part, [h])]
            if anchors:
                hits = combine(hits, anchors)
        if (
            "____" in ref.stem
            and not parts(ref.stem)
            and not bind(ref.stem, [h.text for h in hits])
        ):
            for x in QUOTED.findall(ref.stem):
                if "____" in x:
                    candidates = db.sparse(x)
                    matches = [h for h in candidates if bind(ref.stem, [h.text])]
                    if matches:
                        hits = combine(hits, matches)
                    break
        return hits

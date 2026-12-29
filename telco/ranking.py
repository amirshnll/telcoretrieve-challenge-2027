import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Self

from open_telco_rag.types import SearchResult

from telco.candidates import Branches, Candidate, Reference, pool
from telco.compression import terms
from telco.retrieval import HybridSearch

MEASURE = re.compile(
    r"(?<![\w.+-])([+-]?\d+(?:\.\d+)?)\s*(dBm|dB|GHz|MHz|kHz|Hz|ms|µs|us|ns|s|seconds?|min|bits?|"
    r"octets?|bytes?|km/h|km|Mbps|kbps|%)(?!\w)",
    re.IGNORECASE,
)
FIELD = re.compile(r"\b[a-z]+[A-Z][A-Za-z0-9_]*\b")
STRUCTURE = re.compile(
    r"\b(?:table|cardinality|column|row|data type|attribute|field)\b", re.IGNORECASE
)


def measurements(text: str) -> set[str]:
    return {
        (n.lstrip("+") + unit).lower() for n, unit in MEASURE.findall(text.replace("\u2212", "-"))
    }


def grams(text: str) -> set[tuple[str, str, str]]:
    words = re.findall(r"\w+", text.lower())
    return set(zip(words, words[1:], words[2:]))


@dataclass(frozen=True)
class Signals:
    words: set[str]
    phrases: set[tuple[str, str, str]]
    numbers: set[str]
    anchors: tuple[str, ...]
    fields: set[str]
    table: bool

    @classmethod
    def parse(cls, text: str) -> Self:
        ref = Reference.parse(text)
        return cls(
            terms(ref.stem),
            grams(ref.stem),
            measurements(ref.stem),
            ref.anchors,
            {f.lower() for f in FIELD.findall(ref.stem)},
            bool(STRUCTURE.search(ref.stem)),
        )

    def score(self, body: str) -> float:
        tokens = terms(body)
        score = 0.4 * len(tokens & self.words) / max(1, len(self.words))
        score += 0.6 * len(self.phrases & grams(body)) / max(1, len(self.phrases))
        if self.table and "|" in body:
            score += 0.12
        if self.fields:
            score += 0.65 * len(tokens & self.fields) / len(self.fields)
        if self.numbers:
            score += 0.55 * len(measurements(body) & self.numbers) / len(self.numbers)
        if self.anchors:
            found = sum(
                bool(
                    re.search(
                        r"(?<![\w.-])" + re.escape(item) + r"(?!\w|[.-]\w)", body, re.IGNORECASE
                    )
                )
                for item in self.anchors
            )
            score += 0.9 * found / len(self.anchors)
        return score


@dataclass(frozen=True)
class Profile:
    dense: float
    limit: int
    boost: float

    def __post_init__(self) -> None:
        if not (0 <= self.dense <= 1 and 5 <= self.limit <= 40 and 0 <= self.boost <= 2):
            raise ValueError("Invalid retrieval parameters")

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls(**json.loads(path.read_text()))

    def shortlist(self, items: list[Candidate], features: dict[str, float]) -> list[Candidate]:
        def key(c: Candidate) -> tuple[float, int]:
            return (
                -(60 * c.rrf(self.dense) + self.boost * features[c.doc]),
                c.dense or 20 + c.sparse,
            )

        return sorted((c for c in items if c.rrf(self.dense) > 0), key=key)[: self.limit]

    def rank(self, items: list[Candidate], features: dict[str, float]) -> list[Candidate]:
        selected = self.shortlist(items, features)
        return sorted(selected, key=lambda c: -(c.score + self.boost * features[c.doc]))[:5]


@dataclass(frozen=True)
class RankedSearch:
    base: HybridSearch
    path: Path
    profile: Profile

    def __call__(self, query: str) -> list[SearchResult]:
        branches = Branches.search(self.base, self.path, query)
        if not branches:
            return self.base(query)
        signals = Signals.parse(query)
        entries = pool(branches)
        features = {c.doc: signals.score(c.text) for c in entries}
        selected = self.profile.shortlist(entries, features)
        if not selected:
            return self.base(query)
        hits = {h.doc_id: h for h in branches.dense + branches.sparse}
        reranked = self.base.reranker.rerank(
            branches.stem, [hits[c.doc] for c in selected], top_k=len(selected)
        )
        by_id = {h.doc_id: h for h in reranked}
        scored = [replace(c, score=float(by_id[c.doc].metadata["rerank_score"])) for c in selected]
        return [by_id[c.doc] for c in self.profile.rank(scored, features)]

import re
from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Protocol

from open_telco_rag.types import SearchResult

from telco.compression import terms
from telco.evidence16 import FILLER, UNSAFE, canonical
from telco.fifteen import gate
from telco.spans import parse
from telco.thirteen import bound


class Vectors(Protocol):
    def embed(
        self, texts: list[str], is_query: bool = False, apply_prefix: bool = True
    ) -> list[list[float]]: ...


def concepts() -> dict[str, str]:
    return {
        "entity": "Which network node or function performs this procedure?",
        "definition": "What does this term mean in the technical standard?",
        "quantity": "What is the specified duration, limit, frequency or size?",
        "table": "Which value appears for this parameter in the indicated column?",
        "reference": "Which technical specification or document is referenced?",
        "condition": "Under what conditions is this behavior allowed or required?",
        "sequence": "Which signalling step precedes or follows the event?",
        "joint": "Which two responsibilities or concepts match the two descriptions in order?",
    }


def cosine(x: list[float], y: list[float]) -> float:
    scale = sqrt(sum(a * a for a in x) * sum(b * b for b in y))
    if not isfinite(scale) or scale == 0:
        raise ValueError("Invalid vector")
    return max(-1.0, min(1.0, sum(a * b for a, b in zip(x, y, strict=True)) / scale))


def eligible(stem: str) -> bool:
    return gate(stem) == "open" and not UNSAFE.search(stem) and len(terms(stem)) >= 3


def segments(hits: list[SearchResult]) -> list[str]:
    groups = []
    for h in hits:
        lines = [s.strip() for s in re.split(r"(?<=\.)\s+(?=[A-Z])|\n", h.text)]
        values = [r.header + "\n" + r.body for r in parse(h.text) if r.header]
        values.extend(s for s in lines if "|" not in s and len(terms(s)) >= 3)
        groups.append([s for s in values if bound(s)][:10])
    return list(dict.fromkeys(t for g in groups for t in g))[:40]


@dataclass(frozen=True)
class Decision:
    intent: str
    margin: float
    semantic: tuple[float, ...]

    def __post_init__(self) -> None:
        if (
            self.intent not in concepts()
            or not 0 <= self.margin <= 2
            or not all(-1 <= v <= 1 for v in self.semantic)
        ):
            raise ValueError("Invalid scores")

    def store(self) -> dict[str, object]:
        return {"intent": self.intent, "margin": self.margin, "scores": list(self.semantic)}

    @classmethod
    def read(cls, raw: dict[str, object]) -> "Decision":
        values = raw["scores"]
        if not isinstance(values, list):
            raise TypeError("Missing scores")
        return cls(str(raw["intent"]), float(str(raw["margin"])), tuple(float(x) for x in values))


class Encoder:
    def __init__(self, embedder: Vectors) -> None:
        self.embedder = embedder
        self.labels = embedder.embed(list(concepts().values()), apply_prefix=False)

    def score(self, stem: str, lines: list[str]) -> Decision:
        vectors = self.embedder.embed([stem, *lines], apply_prefix=False)
        if len(vectors) != 1 + len(lines):
            raise ValueError("Bad embedding count")
        q = vectors[0]
        scores = sorted(
            ((cosine(q, v), k) for k, v in zip(concepts(), self.labels, strict=True)), reverse=True
        )
        return Decision(
            scores[0][1], scores[0][0] - scores[1][0], tuple(cosine(q, v) for v in vectors[1:])
        )


@dataclass(frozen=True, order=True)
class Signal:
    score: float
    coverage: float
    similarity: float
    text: str


def signals(stem: str, lines: list[str], d: Decision) -> list[Signal]:
    target = terms(canonical(stem)) - FILLER
    out = []
    for s, sim in zip(lines, d.semantic, strict=True):
        words = terms(canonical(s)) - FILLER
        match = len(words & target)
        recall = match / max(1, len(target))
        precision = match / max(1, len(words))
        out.append(Signal(0.58 * sim + 0.30 * recall + 0.12 * precision, recall, sim, s))
    return sorted(out, reverse=True)

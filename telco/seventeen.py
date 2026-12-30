import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.compression import terms
from telco.evidence16 import UNSAFE, canonical
from telco.fifteen import gate
from telco.language14 import parse
from telco.ninth import merge
from telco.polarity import emit
from telco.relations import NEG
from telco.scoped import Standard
from telco.semantic17 import Decision, eligible, segments, signals
from telco.sixteen import Policy as Last
from telco.thirteen import Policy as Previous
from telco.thirteen import bound

MODES = ("stable", "focused", "wide")


def split(stem: str) -> list[str]:
    parts = re.search(
        r"(?:\(1\)|\(i\)|\bfirst,)\s*(.+?)\s*(?:and\s+|;\s*)"
        r"(?:\(2\)|\(ii\)|second,)\s*(.+?)(?:\.\s+[A-Z]|[.?!]?$)",
        stem,
        re.IGNORECASE,
    )
    if not parts:
        return []
    values = [parts[1].strip(), parts[2].strip()]
    return values if all(len(terms(s)) >= 3 for s in values) else []


def citation(stem: str, lines: list[str]) -> str:
    if not re.search(
        r"\b(?:referenced?|cited|identifier|document|specification)\b",
        stem,
        re.IGNORECASE,
    ):
        return ""
    matches = {}
    for s in lines:
        m = re.search(r'\b3GPP ((?:TS|TR) \d\d\.\d{3}(?:-\d+)?):\s*"([^"]+)"', s)
        if m and len(m[2].split()) >= 3 and m[2].casefold() in stem.casefold():
            matches[m[1]] = s
    return next(iter(matches.values())) if len(matches) == 1 else ""


def combine(parts: list[str], lines: list[str]) -> str:
    if len(parts) != 2:
        return ""
    picked = []
    for part in parts:
        tokens = terms(canonical(part))
        if len(tokens) < 3:
            return ""
        ranked = sorted(
            (
                (len(tokens & terms(canonical(s))) / len(tokens), s)
                for s in lines
                if not NEG.search(s)
            ),
            reverse=True,
        )
        if not ranked or ranked[0][0] < 0.85:
            return ""
        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.08:
            return ""
        picked.append(ranked[0][1])
    text = "\n".join(picked)
    return text if len(set(picked)) == 2 and bound(text) else ""


def chosen(stem: str, lines: list[str], d: Decision, mode: str) -> str:
    if mode == "stable" or not eligible(stem):
        return ""
    ordered = signals(stem, lines, d)
    if not ordered:
        return ""
    top = ordered[0]
    if UNSAFE.search(top.text) or NEG.search(top.text):
        return ""
    margin = top.score - ordered[1].score if len(ordered) > 1 else 1.0
    low = 0.48 if mode == "wide" else 0.62
    if margin < (0.025 if mode == "wide" else 0.055) or top.coverage < low:
        return ""
    if top.similarity < (0.55 if mode == "wide" else 0.64):
        return ""
    if d.intent == "table" and d.margin > 0.025 and "|" not in top.text:
        return ""
    if d.intent == "condition" and d.margin > 0.025:
        return ""
    return top.text


@dataclass(frozen=True)
class Search:
    source: Callable[[str], list[SearchResult]]
    db: Path

    def __call__(self, text: str) -> list[SearchResult]:
        hits = self.source(text)
        ref = parse(text)
        sections = split(ref.stem)
        if ref.citation and sections:
            db = Standard(self.db, ref.citation)
            for s in sections:
                hits = merge(hits, db.sparse(s)[:2])
        return hits


@dataclass(frozen=True)
class Policy:
    mode: str

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError("Invalid policy")

    def choose(
        self, q: ChallengeQuestion, hits: list[SearchResult], cap: int, d: Decision
    ) -> tuple[str, Prompt]:
        if not hits:
            raise ValueError("Missing evidence")
        stem = parse(q.question).stem
        lines = segments(hits)
        if len(lines) != len(d.semantic):
            raise ValueError("Invalid semantic evidence")
        name, old = Last("anchor").choose(q, hits, cap)
        if name == "direct_entity" and q.options:
            return "protect_actor", Previous("focus")(q, hits, cap)
        if gate(stem) in ("structured", "scope"):
            return name, old
        direct = "Letter only." if q.options else "TRUE or FALSE?"
        if text := citation(stem, lines):
            return "citation", emit(q, text, direct, cap)
        sections = split(stem)
        if sections:
            both = combine(sections, lines)
            if both:
                task = "Check both facts in order. " + direct
                return "joint", emit(q, both, task, cap)
            return "joint_fallback", old
        if name == "fallback":
            text = chosen(stem, lines, d, self.mode)
            if text:
                return "semantic_" + d.intent, emit(q, text, direct, cap)
        return name, old

import re
from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.bind18 import Evidence, assignment, citation_id, column, ordered, quantities
from telco.language14 import parse
from telco.meaning import VALUE
from telco.polarity import emit
from telco.relations import EXCEPT, NEG
from telco.semantic17 import Decision, segments
from telco.seventeen import Policy as Previous
from telco.seventeen import split

MODES = ("pair", "align", "units", "strict")


def baseline(q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> tuple[str, Prompt]:
    neutral = Decision("entity", 0.0, (0.0,) * len(segments(hits)))
    return Previous("stable").choose(q, hits, cap, neutral)


def pair_claim(text: str) -> tuple[str, ...]:
    if text.count(" / ") != 1:
        return ()
    match = re.search(
        r"\b(?:are|is|were|be)\s+([^/;]{1,70}?) / ([^/;]{1,70}?)"
        r"(?=\s+respectively\b|\s+for\s+\(1\)|[.]?$)",
        text,
        re.IGNORECASE,
    )
    return (match[1].strip(), match[2].strip()) if match else ()


def proposed(role: str, stem: str) -> str:
    if role == "quantity":
        values = list(VALUE.finditer(stem))
        return values[0][0] if len(values) == 1 else ""
    if role == "citation":
        refs = re.findall(r"\b(?:TS|TR) \d\d\.\d{3}(?:-\d+)?\b", stem)
        return refs[0] if len(refs) == 1 else ""
    if role == "actor":
        rule = (
            r"(?:^(?i:the )?|[,:]\s*(?i:the )?|\b(?:to|with) the )([A-Z][A-Z0-9-]{1,14})"
            r"(?=\s+(?:shall|must|is required|is tasked|to)\b|\.?$)"
        )
        claims = re.findall(rule, stem)
        return claims[0] if len(claims) == 1 else ""
    if role == "column":
        pattern = r"(?:\bis |reads |carries the value |marked )([^,;]{1,45}?)\.?$"
        m = re.search(pattern, stem, re.IGNORECASE)
        return m[1].strip('" ') if m else ""
    return ""


def frame(e: Evidence, stem: str, mc: bool, mode: str) -> str:
    if len(e.values) == 2:
        u, v = e.values
        if mc:
            return f"First: {u}. Second: {v}. Match in that order. Letter only."
        claims = pair_claim(stem)
        if not claims:
            return ""
        x, y = claims
        if mode == "strict":
            return (
                f"Compare the ordered lists exactly. Source: [{u}, {v}]. "
                f"Claim: [{x}, {y}]. Identical in order? TRUE or FALSE?"
            )
        return (
            f"Source 1: {u}. Claim 1: {x}.\nSource 2: {v}. Claim 2: {y}.\n"
            "Do BOTH pairs match exactly? Any mismatch means FALSE. TRUE or FALSE?"
        )
    a = e.values[0]
    if mc:
        return f"Source {e.role}: {a}. Match the value. Letter only."
    b = proposed(e.role, stem)
    if not b:
        return ""
    if mode == "strict":
        return f"Reference: [{a}]. Proposed: [{b}]. Are they equal? TRUE or FALSE?"
    return f"Source {e.role}: {a}\nClaim: {b}\nSame {e.role}? TRUE or FALSE?"


@dataclass(frozen=True)
class Policy:
    mode: str

    def __post_init__(self) -> None:
        if self.mode not in (*MODES, "stable"):
            raise ValueError("Invalid mode")

    def choose(
        self, q: ChallengeQuestion, hits: list[SearchResult], cap: int
    ) -> tuple[str, Prompt]:
        if not hits:
            raise ValueError("Missing evidence")
        route, p = baseline(q, hits, cap)
        stem = parse(q.question).stem
        if self.mode == "stable" or NEG.search(stem) or EXCEPT.search(stem):
            return route, p
        source = None
        if split(stem):
            source = ordered(stem, hits)
        elif self.mode != "pair":
            if not q.options:
                source = citation_id(stem, hits) or column(stem, hits) or assignment(stem, hits)
            if not source and self.mode in {"units", "strict"}:
                source = quantities(q, stem, hits)
        if source and (task := frame(source, stem, bool(q.options), self.mode)):
            name = "pair" if len(source.values) == 2 else "compare_" + source.role
            return name, emit(q, source.text, task, cap)
        return route, p

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        return self.choose(q, hits, cap)[1]

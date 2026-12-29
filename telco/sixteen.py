import re
from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.eleven import modal
from telco.evidence16 import excerpt, resolve
from telco.fifteen import gate
from telco.language14 import parse
from telco.polarity import emit
from telco.transfer15 import Conservative

MODES = ("guard", "direct", "anchor", "lean")


def subject(text: str, category: str) -> str:
    if category == "entity":
        m = re.match(
            r"(?i:(?:the specification requires |it is mandatory for )?(?:the"
            r" )?)([A-Z][A-Z0-9-]{1,14}) (?:shall|must|has to|is required to|to)\b",
            text,
        )
    elif category == "definition":
        m = re.match(
            r"(?:(?:in |according to )[^,]+,\s*)?(?:the (?:term|expression|phrase) )?(.{1,80}?)"
            r" (?:means|describes|refers to|denotes|is defined as)\b",
            text,
            re.IGNORECASE,
        )
        if m and re.match(r"(which|what|how|who|where|when|does|is)\b", m[1], re.IGNORECASE):
            return ""
    else:
        return ""
    return m[1].strip() if m else ""


@dataclass(frozen=True)
class Policy:
    mode: str

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError("Invalid policy")

    def choose(
        self, q: ChallengeQuestion, hits: list[SearchResult], cap: int
    ) -> tuple[str, Prompt]:
        if not hits:
            raise ValueError("No passages")
        stem = parse(q.question).stem
        prior = Conservative("compact")
        if self.mode == "guard" or gate(stem) != "open" or modal(stem, q.options):
            return "guard_" + gate(stem), prior(q, hits, cap)
        task = "Letter only." if q.options else "TRUE or FALSE?"
        e = resolve(stem, hits)
        if e:
            claim = subject(stem, e.label) if not q.options else ""
            if claim and self.mode != "direct":
                task = f"Source: {e.value}\nClaim: {claim}\nSame {e.label}? TRUE or FALSE?"
                return "align_" + e.label, emit(q, e.text, task, cap)
            return "direct_" + e.label, emit(q, e.text, task, cap)
        old = prior(q, hits, cap)
        if self.mode == "lean" and (line := excerpt(stem, hits)):
            p = emit(q, line, task, 4096)
            if p.n_tokens < old.n_tokens:
                return "sentence", p
        return "fallback", old

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        return self.choose(q, hits, cap)[1]

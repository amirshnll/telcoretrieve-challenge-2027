import re
from dataclasses import dataclass

from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.bind18 import assignment, citation_id, column, quantities
from telco.eighteen import proposed
from telco.language14 import parse
from telco.relations import EXCEPT, NEG

OUTER = re.compile(
    r"^(?:it is (?:not (?:true|the case)|false|incorrect(?: to say)?) that|"
    r"it is wrong to (?:say|claim) that)\s+",
    re.IGNORECASE,
)
PATTERNS = {
    "actor": (
        (
            r"^(?:It falls to the |To comply, the |The )([A-Z][A-Z0-9-]{1,14}) "
            r"(?:to |has an obligation |must |is tasked |shall |is required )"
        ),
        r"\b(?:applies to|rests with) the ([A-Z][A-Z0-9-]{1,14})\.?$",
        r"\b(?:required|obliged) to .+ is the ([A-Z][A-Z0-9-]{1,14})\.?$",
    ),
    "term": (
        (
            r"^(?:The (?:meaning|definition) of )(.{1,62}?) "
            r"(?:reads as follows:|is )"
        ),
        (
            r"^(?:(?:In this context|In the terminology of the specification|"
            r"By definition), |The (?:term|designation|expression) )?(.{1,62}?) "
            r"(?:means|denotes|stands for|describes|refers to|is the name given to) "
        ),
    ),
    "column": (
        r'\brow "[^"]+" has (.{1,42}?) in column "',
        r"\btable gives (.{1,42}?) as the ",
        r"\bcarries the value (.{1,42}?) in ",
        (
            r"\b(?:is marked|reads|"
            r'is recorded as|corresponding to "[^"]+" is) (.{1,42}?)\.?$'
        ),
        r"^(.{1,42}?) is the specified .+ for ",
    ),
}


def split_claim(text: str) -> tuple[str, bool]:
    stem = parse(text).stem
    m = OUTER.match(stem)
    return (stem.removeprefix(m[0]), True) if m else (stem, False)


def identify(role: str, stem: str) -> str:
    if role not in PATTERNS:
        return proposed(role, stem)
    values = {m[1].strip(' "') for pattern in PATTERNS[role] if (m := re.search(pattern, stem))}
    if role == "actor" and (a := proposed(role, stem)):
        values.add(a)
    return values.pop() if len(values) == 1 else ""


@dataclass(frozen=True)
class Pair:
    text: str
    expected: str
    claimed: str

    def __post_init__(self) -> None:
        if not all(x.strip() for x in (self.text, self.expected, self.claimed)):
            raise ValueError("Empty binding")

    def task(self, inverted: bool) -> str:
        test = "Different" if inverted else "Same"
        return f"Source: {self.expected}\nClaim: {self.claimed}\n{test}? TRUE or FALSE?"


def match(q: ChallengeQuestion, stem: str, hits: list[SearchResult]) -> Pair | None:
    if q.options or NEG.search(stem) or EXCEPT.search(stem):
        return None
    e = (
        citation_id(stem, hits)
        or column(stem, hits)
        or assignment(stem, hits)
        or quantities(q, stem, hits)
    )
    if e and len(e.values) == 1 and (b := identify(e.role, stem)):
        return Pair(e.text, e.values[0], b)
    return None


def assertion(stem: str, inverted: bool, mode: str) -> str:
    if inverted:
        return "Check the inner claim then invert once. TRUE or FALSE?"
    if mode == "scope":
        if NEG.search(stem):
            return "Check what is NOT allowed or stated. TRUE or FALSE?"
        if EXCEPT.search(stem):
            return "Respect exceptions. TRUE or FALSE?"
        return "Does the evidence support the claim? TRUE or FALSE?"
    return "TRUE or FALSE?"

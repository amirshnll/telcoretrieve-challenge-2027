import re
from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.bind18 import assignment, citation_id, column, quantities
from telco.claim20 import Pair, identify, split_claim
from telco.eighteen import Policy as Previous
from telco.language14 import parse
from telco.nineteen import Policy as Base
from telco.nineteen import parts
from telco.polarity import emit
from telco.precision19 import Precision
from telco.relations import EXCEPT, NEG
from telco.reserve19 import Balanced
from telco.twenty import BASIC, DEPENDENT, pack

TRUTH = ("safe", "fields", "exact")
CHOICE = ("plain", "cue", "verify")


def anchor(q: ChallengeQuestion, body: str) -> str:
    stem = parse(q.question).stem
    if NEG.search(stem) or EXCEPT.search(stem) or DEPENDENT.search(stem):
        return ""
    values = [
        v
        for v in q.options.values()
        if 1 < len(v) <= 55
        and re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", body, re.IGNORECASE)
    ]
    if len(values) != 1 or NEG.search(body) or EXCEPT.search(body):
        return ""
    if any(v != values[0] and v.casefold() in body.casefold() for v in q.options.values()):
        return ""
    return str(values[0])


def hint(q: ChallengeQuestion, body: str, prior: str, mode: str) -> str:
    if mode == "plain":
        return prior
    if (word := anchor(q, body)) and count_tokens(word) <= 8:
        return f"Source mentions {word}. Check relevance. Letter only."
    if mode == "verify":
        return "Match evidence, ignore position. Letter only."
    return prior


def task(pair: Pair, inverted: bool) -> str:
    label = "different" if inverted else "identical"
    return f"Are [{pair.expected}] and [{pair.claimed}] {label}? TRUE or FALSE?"


def eligible(role: str, mode: str) -> bool:
    return mode == "exact" or role == "quantity" or mode == "fields" and role == "column"


def truth(
    q: ChallengeQuestion, hits: list[SearchResult], mode: str, cap: int
) -> tuple[str, Prompt]:
    stem, inverted = split_claim(q.question)
    if not NEG.search(stem) and not EXCEPT.search(stem):
        source = (
            quantities(q, stem, hits)
            or column(stem, hits)
            or assignment(stem, hits)
            or citation_id(stem, hits)
        )
        if (
            source
            and (inverted or eligible(source.role, mode))
            and (b := identify(source.role, stem))
        ):
            pair = Pair(source.text, source.values[0], b)
            return "value_" + source.role, emit(q, pair.text, task(pair, inverted), cap)
    route, p = Previous("align").choose(q, hits, 4096)
    if inverted:
        text, _ = parts(q, p)
        return "invert", pack(
            q,
            text,
            "Negated assertion. If supported before negation, answer FALSE. Otherwise TRUE.",
            cap,
        )
    return Precision("medium").reduce(q, route, p, cap)


@dataclass(frozen=True)
class Guard(Base):
    def __post_init__(self) -> None:
        tf, _, mc = self.mode.partition("-")
        if tf not in TRUTH or mc not in CHOICE:
            raise ValueError("Invalid group")

    def choose(
        self, q: ChallengeQuestion, hits: list[SearchResult], cap: int
    ) -> tuple[str, Prompt]:
        tf, _, mc = self.mode.partition("-")
        if not hits:
            raise ValueError("Missing evidence")
        if not q.options:
            return truth(q, hits, tf, cap)
        route, prior = Previous("align").choose(q, hits, 4096)
        name, p = Balanced("careful").reduce(q, route, prior, cap)
        if route not in BASIC or mc == "plain":
            return name, p
        body, old = parts(q, p)
        new = hint(q, body, old, mc)
        if new == old:
            return name, p
        opts = "".join(f"\n{k}. {v}" for k, v in q.options.items())
        text = f"{body}\n\n{q.question}{opts}\n{new}"
        n = count_tokens(text)
        if n > min(cap, 4096):
            raise ValueError("Excessive budget")
        return mc, Prompt([{"role": "user", "content": text}], text, n, 1)

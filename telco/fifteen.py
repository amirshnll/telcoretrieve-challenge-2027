import re
from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.adaptive12 import body
from telco.align15 import Pair, align
from telco.balanced import prompt
from telco.eleven import modal
from telco.evidence11 import parts
from telco.fourteen import Policy as Short
from telco.fourteen import identify
from telco.ground14 import focus
from telco.language14 import parse
from telco.polarity import QUOTED, emit
from telco.relations import EXCEPT, NEG
from telco.tenth import select
from telco.thirteen import Policy as Prior
from telco.thirteen import claim

MODES = ("base", "compare", "strict", "compact")


def gate(stem: str) -> str:
    if parts(stem) or "____" in stem or "[value]" in stem:
        return "structured"
    if (
        EXCEPT.search(stem)
        or NEG.search(stem)
        or re.search(
            r"\b(?:if|unless|except|otherwise|only if|provided that)\b", stem, re.IGNORECASE
        )
    ):
        return "scope"
    if QUOTED.search(stem):
        return "quoted"
    return "open"


def task(pair: Pair, mode: str) -> str:
    if mode == "strict":
        return (
            f"Document: {pair.source}\nQuestion: {pair.claim}\nTRUE only for an exact match. TRUE"
            " or FALSE?"
        )
    return (
        f"Source: {pair.source}\nClaim: {pair.claim}\nSame"
        f" {pair.category if pair.category in ('entity', 'definition') else 'value'}? TRUE or"
        " FALSE?"
    )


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
        prior = Prior("focus")
        reason = gate(stem)
        if self.mode == "base" or reason == "structured" or modal(stem, q.options):
            return prior.choose(q, hits, cap)
        if not q.options and reason == "scope":
            if re.search(
                r"\bdoes not (?:define|describe|refer to)\b", stem, re.IGNORECASE
            ) and QUOTED.search(stem):
                return "denied", select(42)(q, hits, cap)
            proposed = claim(stem)
            if proposed and proposed[1] and not EXCEPT.search(stem):
                return "negative", prompt(q, hits, cap)
            return prior.choose(q, hits, cap)
        if reason == "quoted" and (q.options or len(QUOTED.findall(stem)) > 1):
            return "quoted", prompt(q, hits, cap)
        if q.options:
            name, e = identify(stem, q, hits)
            if e.text and reason == "open":
                return "mc_" + name, Short("short")(q, hits, cap)
        elif pair := align(stem, hits):
            if self.mode == "compact" and pair.category == "table":
                return "compact_table", emit(q, pair.text, "TRUE or FALSE?", cap)
            return self.mode + "_" + pair.category, emit(q, pair.text, task(pair, self.mode), cap)
        if self.mode == "compact" and reason == "open":
            previous = prior(q, hits, 4096)
            text = focus(stem, body(previous, q), 42)
            if text:
                shorter = emit(q, text, "Letter only." if q.options else "TRUE or FALSE?", cap)
                if shorter.n_tokens < previous.n_tokens:
                    return "compact_open", shorter
        return prior.choose(q, hits, cap)

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        return self.choose(q, hits, cap)[1]

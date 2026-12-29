import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.adaptive12 import body
from telco.balanced import prompt
from telco.eleven import modal
from telco.evidence11 import parts
from telco.ground14 import Evidence, authority, entry, focus, glossary, numeric, semantic
from telco.language14 import intent, parse
from telco.meaning import VALUE
from telco.ninth import merge
from telco.polarity import emit
from telco.relations import EXCEPT, NEG
from telco.scoped import Standard
from telco.thirteen import Policy as Previous
from telco.thirteen import claim


def signal(stem: str, options: dict[str, str]) -> str:
    if VALUE.search(stem) or "[value]" in stem or any(VALUE.fullmatch(v) for v in options.values()):
        return "numeric"
    return intent(stem, options)


def augment(first: list[SearchResult], extra: list[SearchResult]) -> list[SearchResult]:
    return merge(first, extra)


@dataclass(frozen=True)
class Search:
    source: Callable[[str], list[SearchResult]]
    path: Path

    def __call__(self, question: str) -> list[SearchResult]:
        hits = self.source(question)
        ref = parse(question)
        if not ref.citation or "____" in ref.stem or parts(ref.stem):
            return hits
        return augment(hits, Standard(self.path, ref.citation).sparse(semantic(ref.stem)))


def identify(stem: str, q: ChallengeQuestion, hits: list[SearchResult]) -> tuple[str, Evidence]:
    for name, method in (("table", entry), ("definition", glossary), ("entity", authority)):
        result = method(stem, hits)
        if result.text:
            return name, result
    units = numeric(stem, q.options, hits)
    return ("units", units) if units.text else (signal(stem, q.options), Evidence())


def instruction(stem: str, q: ChallengeQuestion, e: Evidence, mode: str) -> str:
    summary = (
        f"{e.label}: {e.value}\n" if e.value and (mode == "focused" or e.label == "Value") else ""
    )
    if q.options:
        return summary + "Letter only."
    proposed = claim(stem)
    if e.value and proposed:
        word, negative = proposed
        return (
            f"Source: {e.value}\nClaim: {word}\nAre these"
            f" {'different' if negative else 'identical'}? TRUE or FALSE?"
        )
    return summary + "TRUE or FALSE?"


GUIDE = {
    "table": "Check the row and column.",
    "sequence": "Check the order of events.",
    "condition": "Check all conditions.",
    "numeric": "Check units and limits.",
    "definition": "Match the exact meaning.",
    "entity": "Check who acts.",
    "normative": "Distinguish permission from requirement.",
}


@dataclass(frozen=True)
class Policy:
    mode: str

    def __post_init__(self) -> None:
        if self.mode not in {"focused", "short", "matched"}:
            raise ValueError(self.mode)

    def choose(
        self, q: ChallengeQuestion, hits: list[SearchResult], cap: int
    ) -> tuple[str, Prompt]:
        if not hits:
            raise ValueError("Missing evidence")
        stem = parse(q.question).stem
        if parts(stem) or modal(stem, q.options):
            return Previous("focus").choose(q, hits, cap)
        name, e = identify(stem, q, hits)
        if not q.options and (proposal := claim(stem)) and proposal[1]:
            return "negative", prompt(q, hits, cap)
        if e.text:
            return name, emit(q, e.text, instruction(stem, q, e, self.mode), cap)
        if "[value]" in stem and not re.search(
            r"\b(?:convert|conversion|express)\b", stem, re.IGNORECASE
        ):
            return "quantity", prompt(q, hits, cap)
        route, prior = Previous("focus").choose(q, hits, 4096)
        if (
            route != "eleven"
            or "____" in stem
            or "[value]" in stem
            or EXCEPT.search(stem)
            or NEG.search(stem)
        ):
            if prior.n_tokens > cap:
                raise ValueError("Capacity")
            return route, prior
        text = body(prior, q)
        if not text:
            return route, Previous("focus")(q, hits, cap)
        compact = focus(stem, text, 42)
        task = instruction(stem, q, e, self.mode)
        if name in GUIDE and self.mode == "focused":
            task = GUIDE[name] + " " + task
        return "open_" + name, emit(q, compact, task, cap)

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        return self.choose(q, hits, cap)[1]

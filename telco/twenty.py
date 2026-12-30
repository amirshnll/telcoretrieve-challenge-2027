import re
from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.claim20 import assertion, match, split_claim
from telco.eighteen import Policy as Previous
from telco.language14 import parse
from telco.nineteen import Policy as Base
from telco.nineteen import parts, terms
from telco.precision19 import Precision, window
from telco.relations import EXCEPT, NEG
from telco.reserve19 import Balanced

MC = ("front", "last", "post", "alpha")
TF = ("contrast", "scope", "compact")
DEPENDENT = re.compile(
    r"\b(?:above|below|preceding|former|latter|(?:option|answer|choice) [A-E]|"
    r"[A-E] (?:and|or) [A-E])\b",
    re.IGNORECASE,
)
BASIC = {"fallback", "guard_scope", "guard_quoted"}


def relevant(value: str, body: str) -> float:
    full = bool(re.search(r"(?<!\w)" + re.escape(value.strip()) + r"(?!\w)", body, re.IGNORECASE))
    clues = terms(value)
    return 3 * float(full) + len(clues & terms(body)) / max(1, len(clues))


def arrange(q: ChallengeQuestion, mode: str, body: str) -> list[tuple[str, str]]:
    items = list(q.options.items())
    if any(DEPENDENT.search(s) for s in (q.question, *q.options.values())):
        return items
    direction = 0 if mode == "alpha" else 1 if mode == "last" else -1
    if NEG.search(parse(q.question).stem) or EXCEPT.search(q.question):
        direction = 0
    return sorted(
        items, key=lambda pair: (direction * relevant(pair[1], body), pair[1].casefold(), pair[1])
    )


def render(q: ChallengeQuestion, mode: str, body: str, task: str) -> str:
    choices = arrange(q, mode, body)
    lines = [f"{v} [{k}]" if mode == "post" else f"{k}. {v}" for k, v in choices]
    return "\n".join([*lines, task])


def pack(q: ChallengeQuestion, body: str, task: str, cap: int, mode: str = "front") -> Prompt:
    if q.options:
        task = render(q, mode, body, task)
    text = f"{body}\n\n{q.question}\n{task}"
    n = count_tokens(text)
    if not body.strip() or n > min(cap, 4096):
        raise ValueError("Invalid budget")
    return Prompt([{"role": "user", "content": text}], text, n, 1)


@dataclass(frozen=True)
class Policy(Base):
    def __post_init__(self) -> None:
        tf, _, mc = self.mode.partition("-")
        if tf not in TF or mc not in MC:
            raise ValueError("Unknown combination")

    def choose(
        self, q: ChallengeQuestion, hits: list[SearchResult], cap: int
    ) -> tuple[str, Prompt]:
        if not hits:
            raise ValueError("Missing evidence")
        tf, _, mc = self.mode.partition("-")
        stem, inverted = split_claim(q.question)
        if not q.options and (binding := match(q, stem, hits)):
            return "binding", pack(q, binding.text, binding.task(inverted), cap)
        route, prior = Previous("align").choose(q, hits, 4096)
        if q.options:
            _, p = Balanced("careful").reduce(q, route, prior, 4096)
            body, task = parts(q, p)
            if route in BASIC:
                task = "Letter only."
            return mc, pack(q, body, task, cap, mc)
        _, p = Precision("medium").reduce(q, route, prior, 4096)
        body, task = parts(q, p)
        if route in BASIC or inverted:
            if tf == "compact" and count_tokens(body) > 34:
                body = window(q, body, 23)
            if tf != "contrast" or inverted:
                task = assertion(stem, inverted, tf)
        if tf == "contrast" and not inverted and p.n_tokens <= cap:
            return "retain", p
        return tf, pack(q, body, task, cap)

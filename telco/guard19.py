import re
from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.eighteen import Policy as Prior
from telco.language14 import parse
from telco.nineteen import QUALIFIER, Clip, Policy, parts, terms

advanced = ("native", "adaptive", "anchor", "selective")


def focus(q: ChallengeQuestion, body: str, budget: int) -> str:
    text = Clip(budget).extract(q, body)
    if body == text:
        return text
    wanted = terms(parse(q.question).stem)
    options = {x for v in q.options.values() for x in terms(v)}

    def weight(s: str) -> float:
        common = terms(s)
        return (
            2 * len(common & wanted)
            + 5 * len(common & options)
            + min(3, len(QUALIFIER.findall(s)))
            + min(2, len(re.findall(r"\b(?:\d+|[A-Z]{2,})\b", s)))
            + 0.02 * int(count_tokens(s))
        )

    spans = [s.strip() for s in re.split(r"(?<=[.;])\s+|\n+", body) if s.strip()]
    complete = [s for s in spans if count_tokens(s) <= budget]
    if complete:
        best = max(complete, key=weight)
        if weight(best) >= 0.8 * weight(text):
            return best
    return text


def compress(
    g: "Guard", q: ChallengeQuestion, route: str, p: Prompt, cap: int
) -> tuple[str, Prompt]:
    body, _ = parts(q, p)
    n = count_tokens(body)
    keep = route not in {"guard_scope", "guard_quoted", "fallback"}
    if g.mode == "selective":
        limit = 18 if n > 39 else n
    elif g.mode == "adaptive":
        limit = 32 if QUALIFIER.search(body) else 24
    elif g.mode == "anchor":
        limit = 28 if n > 34 else n
    else:
        limit = 29
    if not keep and n > limit:
        chosen = Clip(limit).extract(q, body) if g.mode == "native" else focus(q, body, limit)
        text = p.input_prompt.replace("Passages:\n" + body, "Passages:\n" + chosen, 1)
        if count_tokens(text) < p.n_tokens:
            if count_tokens(text) > min(cap, 4096):
                raise ValueError("Invalid budget")
            return "clip", Prompt([{"role": "user", "content": text}], text, count_tokens(text), 1)
    if p.n_tokens > min(cap, 4096):
        raise ValueError("Prompt exceeds budget")
    return "keep", p


@dataclass(frozen=True)
class Guard(Policy):
    def __post_init__(self) -> None:
        if self.mode not in advanced:
            raise ValueError("Invalid guard")

    def choose(
        self, q: ChallengeQuestion, hits: list[SearchResult], cap: int
    ) -> tuple[str, Prompt]:
        route, p = Prior("align").choose(q, hits, 4096)
        return compress(self, q, route, p, cap)


def policy(mode: str) -> Policy:
    return Guard(mode) if mode in advanced else Policy(mode)

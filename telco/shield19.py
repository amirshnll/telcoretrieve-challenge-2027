import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.eighteen import Policy as Prior
from telco.guard19 import focus
from telco.language14 import parse
from telco.nineteen import Policy, parts, terms

limits = {
    "exact": (6, 36, 22),
    "match": (5, 34, 19),
    "coverage": (5, 31, 16),
    "guarded": (4, 32, 14),
}


def shared(a: str, b: str) -> int:
    x, y = [re.findall(r"\w+", s.casefold()) for s in (a, b)]
    return SequenceMatcher(None, x, y, autojunk=False).find_longest_match().size


def protect(pol: "Shield", q: ChallengeQuestion, body: str) -> bool:
    stem = parse(q.question).stem
    window = shared(stem, body)
    if window >= limits[pol.mode][0]:
        return True
    clues = terms(stem)
    overlap = len(clues & terms(body))
    if pol.mode in {"coverage", "guarded"} and overlap >= 3 and overlap >= 0.60 * len(clues):
        return True
    return bool(pol.mode == "guarded" and "|" in body and overlap >= 2)


@dataclass(frozen=True)
class Shield(Policy):
    def __post_init__(self) -> None:
        if self.mode not in limits:
            raise ValueError("Invalid protection level")

    def reduce(self, q: ChallengeQuestion, route: str, p: Prompt, cap: int) -> tuple[str, Prompt]:
        _, threshold, limit = limits[self.mode]
        body, _ = parts(q, p)
        basic = route in {"fallback", "guard_scope", "guard_quoted"}
        if basic and count_tokens(body) > threshold and not protect(self, q, body):
            snippet = focus(q, body, limit)
            text = p.input_prompt.replace("Passages:\n" + body, "Passages:\n" + snippet, 1)
            n = count_tokens(text)
            if n > min(cap, 4096):
                raise ValueError("Invalid compressed prompt")
            if n < p.n_tokens:
                return "clip", Prompt([{"role": "user", "content": text}], text, n, 1)
        if p.n_tokens > min(cap, 4096):
            raise ValueError("Invalid original prompt")
        return "keep", p

    def choose(
        self, q: ChallengeQuestion, hits: list[SearchResult], cap: int
    ) -> tuple[str, Prompt]:
        route, p = Prior("align").choose(q, hits, 4096)
        return self.reduce(q, route, p, cap)

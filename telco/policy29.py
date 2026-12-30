from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.anchor29 import action, restore
from telco.claim20 import split_claim
from telco.fields28 import field
from telco.mapping21 import Layout
from telco.policy22 import compose
from telco.policy25 import shell
from telco.relations import EXCEPT, NEG
from telco.selective28 import Selective
from telco.trial21 import Strategy
from telco.verify19 import context

ROUTES = {
    "base": (),
    "scope": ("restore",),
    "roles": ("actor",),
    "labels": ("term",),
    "rows": ("rows",),
    "bound": ("actor", "term"),
    "ordered": ("rows", "actor"),
    "full": ("actor", "term", "rows", "restore"),
    "guard": ("actor", "restore"),
    "label_scope": ("actor", "term", "restore"),
}
MODES = tuple(ROUTES)


def refine(
    mode: str, q: Question, raw: Prompt, texts: tuple[str, ...], cap: int
) -> tuple[Prompt, str]:
    if raw.n_tokens > min(cap, 4096):
        raise ValueError("Invalid parent budget")
    stem, inverted = split_claim(q.question)
    allowed = ROUTES[mode]
    if (
        q.options
        or not allowed
        or inverted
        or raw.n_tokens > 3800
        or NEG.search(stem)
        or EXCEPT.search(stem)
    ):
        return raw, "parent"
    body = context(q, raw.input_prompt)
    b = action(stem, texts) or field(q, texts)
    if b is not None and b.role in allowed and count_tokens(b.body) <= 100:
        if b.role == "actor":
            task = f"Source entity: {b.expected}. Claimed entity: {b.claimed}. Same entity?"
        elif b.role == "term":
            task = f'Compare the two names literally: "{b.expected}" and "{b.claimed}". Equal?'
        else:
            task = "Do both values match the corresponding keys?"
        proposed = compose(q, b.body, task + " TRUE or FALSE?")
        if proposed.n_tokens <= min(cap, raw.n_tokens + 24):
            return proposed, b.role
        return raw, "budget"
    if "restore" in allowed and b is None and (line := restore(stem, body, texts)):
        prefix, suffix = shell(q, raw.input_prompt)
        text = prefix + line + suffix
        n = count_tokens(text)
        if n > min(cap, raw.n_tokens + 16) or count_tokens(line) > 80:
            return raw, "budget"
        if context(q, text) != line or shell(q, text) != (prefix, suffix):
            raise ValueError("Evidence boundary drift")
        return Prompt([{"role": "user", "content": text}], text, n, 1), "restore"
    return raw, "parent"


@dataclass(frozen=True)
class Policy(Strategy):
    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError("Unknown verification policy")

    def decide(
        self, q: Question, evidence: list[SearchResult], cap: int
    ) -> tuple[Layout, Prompt, str]:
        layout, raw = Selective("structured").prepare(q, evidence, cap)
        prompt, route = refine(
            self.mode, layout.question, raw, tuple(x.text for x in evidence), cap
        )
        return layout, prompt, route

    def prepare(self, q: Question, evidence: list[SearchResult], cap: int) -> tuple[Layout, Prompt]:
        layout, prompt, _ = self.decide(q, evidence, cap)
        return layout, prompt

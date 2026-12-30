from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.binding27 import Binding, bind
from telco.mapping21 import Layout
from telco.policy22 import compose
from telco.policy25 import Policy as Parent
from telco.trial21 import Strategy

ROLES = {
    "fusion": (),
    "terms": ("term",),
    "rows": ("rows",),
    "numbers": ("gap", "quantity"),
    "fields": ("term", "rows", "gap"),
    "all": ("term", "rows", "gap", "quantity", "actor"),
    "brief": ("term", "rows", "gap", "quantity", "actor"),
    "source": ("term", "rows", "gap"),
}
MODES = tuple(ROLES)


def revise(
    mode: str, layout: Layout, raw: Prompt, b: Binding | None, cap: int
) -> tuple[Prompt, str]:
    if raw.n_tokens > cap:
        raise ValueError("Invalid parent budget")
    if b is None or b.role not in ROLES[mode]:
        return raw, "parent"
    body = b.body
    q = layout.question
    if count_tokens(body) > 100:
        return raw, "budget"
    task = "Letter only." if q.options else "TRUE or FALSE?"
    if b.claimed:
        label = {"term": "term", "actor": "entity", "quantity": "quantity"}[b.role]
        if mode == "brief":
            task = f"Same {label}: [{b.expected}] vs [{b.claimed}]? TRUE or FALSE?"
        elif mode == "source":
            task = f"Verify the {label} against the source. TRUE or FALSE?"
        else:
            task = f"Source [{b.expected}]. Claim [{b.claimed}]. Same {label}? TRUE or FALSE?"
    elif b.role == "rows":
        task = "Match both rows in order. " + task
    elif b.role == "gap":
        task = "Match the quantity and unit. " + task
    prompt = compose(q, body, task)
    if prompt.n_tokens > min(cap, raw.n_tokens + 24):
        return raw, "budget"
    return prompt, b.role


@dataclass(frozen=True)
class Policy(Strategy):
    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError("Unknown evidence mode")

    def decide(
        self, q: Question, evidence: list[SearchResult], cap: int
    ) -> tuple[Layout, Prompt, str]:
        layout, raw = Parent("focus").prepare(q, evidence, cap)
        field = bind(q, tuple(h.text for h in evidence)) if self.mode != "fusion" else None
        prompt, route = revise(self.mode, layout, raw, field, cap)
        return layout, prompt, route

    def prepare(self, q: Question, evidence: list[SearchResult], cap: int) -> tuple[Layout, Prompt]:
        layout, prompt, _ = self.decide(q, evidence, cap)
        return layout, prompt

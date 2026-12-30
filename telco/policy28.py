from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.binding27 import Binding
from telco.fields28 import field
from telco.mapping21 import Layout
from telco.policy22 import compose
from telco.policy27 import Policy as Parent
from telco.trial21 import Strategy
from telco.verify19 import context

ROLES = {
    "base": (),
    "terms": ("term",),
    "slots": ("gap",),
    "rows": ("rows",),
    "compact": (),
    "literal": ("term", "gap"),
    "combined": ("term", "gap", "rows"),
    "lean": ("term", "gap", "rows"),
    "lean_terms": ("term",),
}
MODES = tuple(ROLES)


def compact(q: Question, raw: Prompt) -> tuple[Prompt, str]:
    text = raw.input_prompt
    old = "\n\nQuestion: " + q.question
    if not text.startswith("Passages:\n") or text.count(old) != 1:
        return raw, "parent"
    body = context(q, text)
    before, _, after = text.rpartition(old)
    if before != "Passages:\n" + body:
        return raw, "parent"
    revised = body + "\n\n" + q.question + after
    n = count_tokens(revised)
    if n >= raw.n_tokens or context(q, revised) != body:
        return raw, "parent"
    return Prompt([{"role": "user", "content": revised}], revised, n, 1), "compact"


def revise(
    mode: str, layout: Layout, raw: Prompt, b: Binding | None, cap: int
) -> tuple[Prompt, str]:
    if raw.n_tokens > min(cap, 4096):
        raise ValueError("Invalid parent budget")
    q = layout.question
    if b is None or b.role not in ROLES[mode]:
        if mode in ("lean", "lean_terms", "compact"):
            return compact(q, raw)
        return raw, "parent"
    task = "Letter only." if q.options else "TRUE or FALSE?"
    if b.role == "term":
        task = (
            f"Compare labels only. Source: [{b.expected}] Claim: [{b.claimed}] Same label? " + task
        )
    elif b.role == "gap":
        task = f"Missing quantity in source: {b.expected}. " + task
    else:
        task = "Compare each row in the requested order. " + task
    if count_tokens(b.body) > 100 or raw.n_tokens > 3800:
        return raw, "budget"
    prompt = compose(q, b.body, task)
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
        layout, raw = Parent("fusion").prepare(q, evidence, cap)
        bound = field(q, tuple(h.text for h in evidence)) if ROLES[self.mode] else None
        prompt, route = revise(self.mode, layout, raw, bound, cap)
        return layout, prompt, route

    def prepare(self, q: Question, evidence: list[SearchResult], cap: int) -> tuple[Layout, Prompt]:
        layout, prompt, _ = self.decide(q, evidence, cap)
        return layout, prompt

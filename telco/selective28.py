import re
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
from telco.policy28 import compact, revise
from telco.trial21 import Strategy
from telco.verify19 import context

MODES = ("base", "refs", "table", "heading", "structured", "target", "selective")
REF = re.compile(r"\d+(?:\.\d+){2,}(?:[a-zA-Z])?")


def refine(
    mode: str, layout: Layout, raw: Prompt, b: Binding | None, cap: int
) -> tuple[Prompt, str]:
    if raw.n_tokens > min(cap, 4096):
        raise ValueError("Invalid budget")
    q = layout.question
    if mode in ("refs", "structured", "target", "selective") and b and b.role == "rows":
        values = b.expected.split(" / ")
        if len(values) == 2 and all(REF.fullmatch(v) for v in values):
            return revise("rows", layout, raw, b, cap)
    if mode in ("heading", "target", "selective") and b and b.role == "term":
        task = f'Is the heading of this entry "{b.claimed}"? TRUE or FALSE?'
        if count_tokens(b.body) <= 100 and raw.n_tokens < 3800:
            result = compose(q, b.body, task)
            if result.n_tokens <= min(cap, raw.n_tokens + 16):
                return result, "term"
    if mode in ("table", "structured", "selective"):
        body = context(q, raw.input_prompt)
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        if lines and all(
            s.startswith("|") and s.endswith("|") and s.count("|") >= 3 for s in lines
        ):
            return compact(q, raw)
    return raw, "parent"


@dataclass(frozen=True)
class Selective(Strategy):
    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError("Unknown evidence mode")

    def decide(
        self, q: Question, evidence: list[SearchResult], cap: int
    ) -> tuple[Layout, Prompt, str]:
        layout, raw = Parent("fusion").prepare(q, evidence, cap)
        bound = field(q, tuple(h.text for h in evidence)) if self.mode != "base" else None
        prompt, route = refine(self.mode, layout, raw, bound, cap)
        return layout, prompt, route

    def prepare(self, q: Question, evidence: list[SearchResult], cap: int) -> tuple[Layout, Prompt]:
        layout, prompt, _ = self.decide(q, evidence, cap)
        return layout, prompt

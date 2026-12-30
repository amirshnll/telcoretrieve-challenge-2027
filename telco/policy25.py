from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.mapping21 import Layout
from telco.policy23 import Policy as Previous
from telco.source25 import Field, extract
from telco.trial21 import Strategy
from telco.verify19 import context

MODES = ("base", "rows", "pairs", "restore", "focus", "trace", "value")
NAMES = {"quantity": "Value", "actor": "Subject", "term": "Term", "table": "Entries"}


def shell(q: Question, text: str) -> tuple[str, str]:
    body = context(q, text)
    start = 0
    if "\n\nQuestion: " + q.question in text:
        prefix, marker, _ = text.partition("Passages:\n")
        if not marker:
            raise ValueError("Missing evidence marker")
        start = len(prefix) + len(marker)
    if text[start:start + len(body)] != body:
        raise ValueError("Unrecognised context boundary")
    return text[:start], text[start + len(body):]


def render(mode: str, field: Field, current: str) -> str:
    if field.role == "table":
        if mode == "trace":
            return field.body + "\nEntries in order: " + field.value
        return field.body
    if mode == "restore":
        return current if field.body in current else field.body
    title = NAMES[field.role]
    note = f"{title}: {field.value}"
    if mode == "trace":
        return note + "\n" + field.body
    if mode == "value" and field.role != "quantity":
        return current
    return field.body + "\n" + note


def adapt(
    mode: str, layout: Layout, base: Prompt, field: Field | None, cap: int
) -> tuple[Prompt, str]:
    if base.n_tokens > min(cap, 4096):
        raise ValueError("Base prompt outside budget")
    if mode == "base" or field is None:
        return base, "base"
    q = layout.question
    if not q.options and (mode == "rows" or field.role != "table"):
        return base, "protected"
    if mode in ("rows", "pairs") and field.role != "table":
        return base, "protected"
    raw = context(q, base.input_prompt)
    body = render(mode, field, raw)
    if body == raw:
        return base, "retained"
    prefix, suffix = shell(q, base.input_prompt)
    text = prefix + body + suffix
    n = count_tokens(text)
    if n > min(cap, base.n_tokens + 20, 4096) or count_tokens(body) > 100:
        return base, "budget"
    if shell(q, text) != (prefix, suffix) or context(q, text) != body:
        raise ValueError("Template changed")
    return Prompt([{"role": "user", "content": text}], text, n, 1), field.role


@dataclass(frozen=True)
class Policy(Strategy):
    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError("Unknown evidence mode")

    def decide(
        self, q: Question, evidence: list[SearchResult], cap: int
    ) -> tuple[Layout, Prompt, str]:
        layout, base = Previous("align").prepare(q, evidence, cap)
        field = extract(q, tuple(x.text for x in evidence))
        result, route = adapt(self.mode, layout, base, field, cap)
        return layout, result, route

    def prepare(self, q: Question, evidence: list[SearchResult], cap: int) -> tuple[Layout, Prompt]:
        layout, prompt, _ = self.decide(q, evidence, cap)
        return layout, prompt

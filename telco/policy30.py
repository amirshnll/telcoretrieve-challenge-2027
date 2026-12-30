from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.anchor29 import action
from telco.binding27 import Binding
from telco.cells24 import association
from telco.claim20 import split_claim
from telco.mapping21 import Layout
from telco.match23 import quantity, sentences
from telco.policy29 import Policy as Previous
from telco.relations import EXCEPT, NEG
from telco.source25 import ORDERED
from telco.trial21 import Strategy
from telco.verify19 import context

MODES = ("base", "literal", "subject", "brief", "values", "pairs", "full", "scoped", "short")
NUMERIC = ("values", "full", "scoped", "short")
PAIRS = ("pairs", "full", "scoped", "short")


def ordered(stem: str, texts: tuple[str, ...]) -> Binding | None:
    pair = association(stem.rstrip(".?"), texts)
    if not pair or any(" / " in v for v in pair.values):
        return None
    a, b = pair.keys
    keys = f"{a} and {b}"
    expected = " / ".join(pair.values)
    patterns = (
        ("The table lists ", f" for {keys} respectively under {pair.column}."),
        (f"For {keys}, the values in column {pair.column} are ", ", in that order."),
    )
    for left, right in patterns:
        if stem.startswith(left) and stem.endswith(right):
            value = stem.removeprefix(left).removesuffix(right)
            if value.count(" / ") == 1 and all(v.strip() for v in value.split(" / ")):
                return Binding("rows", pair.render(), expected, value)
    return None


def target(mode: str, route: str, stem: str, texts: tuple[str, ...]) -> Binding | None:
    if route == "actor":
        return action(stem, texts)
    if route != "parent":
        return None
    if mode in PAIRS and ORDERED.search(stem):
        return ordered(stem, texts)
    if mode in NUMERIC and (ref := quantity(stem, sentences(texts))):
        return Binding("quantity", *ref)
    return None


def cue(mode: str, item: Binding) -> str:
    a, b = item.expected, item.claimed
    if mode in ("subject", "scoped"):
        name = {"actor": "acting party", "rows": "ordered values", "quantity": "quantity"}[
            item.role
        ]
        return f'Compare the {name} in the source "{a}" and claim "{b}". Do they match?'
    if mode in ("brief", "short"):
        return f'Is "{a}" identical to "{b}"?'
    label = {"actor": "names", "rows": "lists in order", "quantity": "quantities"}[item.role]
    return f'Compare the two {label} literally: "{a}" and "{b}". Equal?'


def refine(
    mode: str, q: Question, raw: Prompt, texts: tuple[str, ...], cap: int, route: str
) -> tuple[Prompt, str]:
    if raw.n_tokens > min(cap, 4096):
        raise ValueError("Invalid parent budget")
    stem, inverted = split_claim(q.question)
    if q.options or inverted or mode == "base" or NEG.search(stem) or EXCEPT.search(stem):
        return raw, "parent"
    item = target(mode, route, stem, texts)
    if item is None or item.body != context(q, raw.input_prompt):
        return raw, "parent"
    if any('"' in v or "\n" in v or not v for v in (item.expected, item.claimed)):
        return raw, "parent"
    prefix, sep, _ = raw.input_prompt.rpartition(q.question + "\n")
    if not sep:
        return raw, "parent"
    text = prefix + sep + cue(mode, item) + " TRUE or FALSE?"
    n = count_tokens(text)
    if n > min(raw.n_tokens + 24, cap, 4096):
        return raw, "budget"
    return Prompt([{"role": "user", "content": text}], text, n, 1), item.role


@dataclass(frozen=True)
class Policy(Strategy):
    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError("Unknown verification policy")

    def decide(
        self, q: Question, evidence: list[SearchResult], cap: int
    ) -> tuple[Layout, Prompt, str]:
        layout, raw, route = Previous("bound").decide(q, evidence, cap)
        prompt, kind = refine(
            self.mode, layout.question, raw, tuple(x.text for x in evidence), cap, route
        )
        return layout, prompt, kind

    def prepare(self, q: Question, evidence: list[SearchResult], cap: int) -> tuple[Layout, Prompt]:
        layout, prompt, _ = self.decide(q, evidence, cap)
        return layout, prompt

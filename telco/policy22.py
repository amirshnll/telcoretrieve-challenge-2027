from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.claim20 import split_claim
from telco.evidence22 import CONDITION, select
from telco.mapping21 import Layout
from telco.meaning import equivalents
from telco.relations import EXCEPT, NEG
from telco.trial21 import Strategy
from telco.verify19 import context

MODES = ("compact", "verify", "scope")


def instruction(stem: str, mc: bool, role: str, mode: str) -> str:
    end = "Letter only." if mc else "TRUE or FALSE?"
    if mode == "compact":
        return end
    cue = ""
    if role == "table":
        cue = "Match literal cells in order."
    elif EXCEPT.search(stem):
        cue = "Check the exception first."
    elif NEG.search(stem):
        cue = "Check what is not permitted."
    elif role == "numeric":
        cue = "Check units and values."
    elif CONDITION.search(stem):
        cue = "Match condition and consequence."
    return (cue + " " + end).strip()


def compose(q: Question, body: str, task: str) -> Prompt:
    options = "".join(f"\n{k}. {v}" for k, v in q.options.items())
    text = f"{body}\n\n{q.question}{options}\n{task}"
    n = count_tokens(text)
    if not body.strip() or n > 4096:
        raise ValueError("Invalid prompt")
    return Prompt([{"role": "user", "content": text}], text, n, 1)


@dataclass(frozen=True)
class Revised(Strategy):
    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError("Unsupported policy")

    def prepare(self, q: Question, evidence: list[SearchResult], cap: int) -> tuple[Layout, Prompt]:
        original, base = Strategy("front").prepare(q, evidence, cap)
        stem, inverted = split_claim(q.question)
        if inverted:
            return original, base
        role, body = select(stem, tuple(x.text for x in evidence))
        if role == "base":
            if self.mode != "scope" or not (EXCEPT.search(stem) or NEG.search(stem)):
                return original, base
            body = context(original.question, base.input_prompt)
        if role == "numeric" and self.mode != "compact":
            units = equivalents(body, " ".join([stem, *sorted(q.options.values())]))
            if units:
                body += "\n" + units
        if count_tokens(body) > 120:
            return original, base
        layout = Layout.make(q, "front", body)
        task = instruction(stem, bool(q.options), role, self.mode)
        prompt = compose(layout.question, body, task)
        extra = {"compact": 0, "verify": 8, "scope": 16}[self.mode]
        if prompt.n_tokens > min(base.n_tokens + extra, cap):
            return original, base
        return layout, prompt


@dataclass(frozen=True)
class Score:
    mode: str
    mc: int
    tf: int
    cost: int


def pick(results: list[Score]) -> Score:
    if len({s.mode for s in results}) != len(results) or any(
        s.mode not in MODES or s.cost <= 0 or not 0 <= s.mc <= 50 or not 0 <= s.tf <= 50
        for s in results
    ):
        raise ValueError("Invalid development counts")
    return max(
        (s for s in results if s.cost < 10000),
        key=lambda s: (s.mc + s.tf, min(s.mc, s.tf), -s.cost, s.mode),
    )

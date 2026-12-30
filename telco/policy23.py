from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.claim20 import Pair, split_claim
from telco.evidence22 import table
from telco.guard20 import task
from telco.mapping21 import Layout, protected
from telco.match23 import actor, quantity, sentences
from telco.policy22 import compose
from telco.rescue23 import recover
from telco.trial21 import Strategy
from telco.verify19 import context

MODES = ("align", "units", "direct")


@dataclass(frozen=True)
class Change:
    route: str
    body: str
    task: str
    extra: int


def replacement(q: Question, texts: tuple[str, ...], body: str, mode: str) -> Change | None:
    stem, inverted = split_claim(q.question)
    if inverted or (q.options and protected(q)):
        return None
    if any("|" in text for text in texts):
        cells = table(stem, list(texts))
        if "; " in cells and cells.count(" = ") == 2:
            instruction = "Letter only." if q.options else "TRUE or FALSE?"
            return Change("rows", cells, instruction, 0)
    lines = sentences(texts)
    if q.options:
        full = recover(stem, tuple(q.options.values()), body, lines)
        return Change("restored", full, "Letter only.", 21) if full else None
    if mode != "align" and (number := quantity(stem, lines)):
        return Change("quantity", number[0], task(Pair(*number), False), 22)
    if role := actor(stem, lines):
        if mode == "direct":
            cue = f"Source: {role[1]}. Claim: {role[2]}. Same identifier? TRUE or FALSE?"
        else:
            cue = task(Pair(*role), False)
        return Change("actor", role[0], cue, 24)
    return None


@dataclass(frozen=True)
class Policy(Strategy):
    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError("Invalid policy")

    def decide(
        self, q: Question, evidence: list[SearchResult], cap: int
    ) -> tuple[Layout, Prompt, str]:
        prior, base = Strategy("front").prepare(q, evidence, cap)
        body = context(prior.question, base.input_prompt)
        proposal = replacement(q, tuple(x.text for x in evidence), body, self.mode)
        if proposal and count_tokens(proposal.body) <= 120:
            layout = Layout.make(q, "front", proposal.body)
            prompt = compose(layout.question, proposal.body, proposal.task)
            if prompt.n_tokens <= min(cap, base.n_tokens + proposal.extra):
                return layout, prompt, proposal.route
        return prior, base, "baseline"

    def prepare(self, q: Question, evidence: list[SearchResult], cap: int) -> tuple[Layout, Prompt]:
        layout, prompt, _ = self.decide(q, evidence, cap)
        return layout, prompt

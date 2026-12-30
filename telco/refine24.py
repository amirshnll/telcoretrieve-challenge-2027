from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.claim20 import split_claim
from telco.mapping21 import Layout
from telco.policy23 import Policy as Previous
from telco.policy24 import pack, pivot
from telco.trial21 import Strategy
from telco.trim24 import compact, fragments, preserve
from telco.verify19 import context

MODES = ("full", "prefix", "period", "guard", "limit", "proof")


def shorten(stem: str, text: str) -> str:
    if "|" in text:
        return text
    brief = fragments(stem, compact(text))
    return brief if preserve(text, brief) else text


def structure(q: Question, body: str, task: str, mode: str) -> Prompt:
    if task == "Letter only." and mode in ("period", "limit", "proof"):
        task = "Letter only"
    if task == "TRUE or FALSE?" and mode in ("period", "guard", "proof"):
        task = "TRUE/FALSE"
    return pack(q, body, task, mode == "prefix")


@dataclass(frozen=True)
class Policy(Strategy):
    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError("Invalid mode")

    def decide(
        self, q: Question, evidence: list[SearchResult], cap: int
    ) -> tuple[Layout, Prompt, str]:
        prior, source, route = Previous("align").decide(q, evidence, cap)
        layout = prior
        raw = context(prior.question, source.input_prompt)
        body = raw
        task = source.input_prompt.splitlines()[-1]
        name = "format"
        pair = pivot(q, tuple(x.text for x in evidence)) if self.mode != "full" else None
        if pair and count_tokens(pair.render()) <= min(70, count_tokens(body) + 10):
            body = pair.render()
            layout = Layout.make(q, "front", body)
            task = "Letter only." if q.options else "Both in order? TRUE or FALSE?"
            name = "pair"
        elif self.mode in ("guard", "limit", "proof"):
            stem, inverted = split_claim(q.question)
            safe = self.mode == "proof" or not task.startswith("Are [")
            if safe and not inverted and route != "restored":
                body = shorten(stem, raw)
                if body != raw:
                    name = "excerpt"
        result = structure(layout.question, body, task, self.mode)
        if result.n_tokens > min(cap, source.n_tokens + (10 if name == "pair" else 0)):
            return prior, source, "fallback"
        return layout, result, name

    def prepare(self, q: Question, evidence: list[SearchResult], cap: int) -> tuple[Layout, Prompt]:
        layout, prompt, _ = self.decide(q, evidence, cap)
        return layout, prompt

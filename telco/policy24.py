from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.cells24 import Association, association
from telco.claim20 import split_claim
from telco.mapping21 import Layout, protected
from telco.policy23 import Policy as Previous
from telco.trial21 import Strategy
from telco.trim24 import compact, fragments
from telco.verify19 import context

MODES = ("plain", "pairs", "focus", "lean")


def cue(task: str) -> str:
    if task == "Letter only.":
        return "Letter"
    return task.replace("TRUE or FALSE?", "TRUE/FALSE")


def pack(q: Question, body: str, instruction: str, dense: bool) -> Prompt:
    sep = " " if dense else ". "
    answers = "".join(f"\n{k}{sep}{v}" for k, v in q.options.items())
    text = f"{body}\n\n{q.question}{answers}\n{instruction}"
    n = count_tokens(text)
    if not body.strip() or not instruction.strip() or n > 4096:
        raise ValueError("Invalid input")
    return Prompt([{"role": "user", "content": text}], text, n, 1)


def pivot(q: Question, texts: tuple[str, ...]) -> Association | None:
    stem, inverted = split_claim(q.question)
    if inverted or (q.options and protected(q)) or not any("|" in text for text in texts):
        return None
    if " and " not in stem.lower() or not any(
        word in stem.lower() for word in ("table", "column", "rows", "respectively")
    ):
        return None
    return association(stem, texts)


@dataclass(frozen=True)
class Policy(Strategy):
    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError("Unknown compression profile")

    def decide(
        self, q: Question, evidence: list[SearchResult], cap: int
    ) -> tuple[Layout, Prompt, str]:
        prior, source, route = Previous("align").decide(q, evidence, cap)
        layout = prior
        raw = context(prior.question, source.input_prompt)
        body = compact(raw)
        task = cue(source.input_prompt.splitlines()[-1])
        dense = self.mode != "plain"
        pair = pivot(q, tuple(x.text for x in evidence)) if dense else None
        name = "format"
        if pair and count_tokens(pair.render()) <= min(70, count_tokens(body) + 10):
            body = pair.render()
            layout = Layout.make(q, "front", body)
            task = "Letter" if q.options else "Both in order? TRUE/FALSE"
            name = "pair"
        elif self.mode in ("focus", "lean"):
            stem, inverted = split_claim(q.question)
            if not inverted and route != "restored":
                body = fragments(stem, body)
                if body != raw:
                    name = "excerpt"
            if self.mode == "lean" and task.startswith("Are ["):
                task = task.replace("Are [", "[").replace("] and [", "] & [")
        result = pack(layout.question, body, task, dense)
        if result.n_tokens > min(cap, source.n_tokens + (10 if name == "pair" else 0)):
            return prior, source, "fallback"
        return layout, result, name

    def prepare(self, q: Question, evidence: list[SearchResult], cap: int) -> tuple[Layout, Prompt]:
        layout, prompt, _ = self.decide(q, evidence, cap)
        return layout, prompt

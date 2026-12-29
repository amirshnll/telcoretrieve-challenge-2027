import re
from dataclasses import dataclass

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.adaptive12 import body
from telco.candidates import Reference
from telco.complement12 import align
from telco.denial import normalize, quotient
from telco.eleven import modal, policy
from telco.evidence11 import parts
from telco.evidence13 import Column, measure, pair_context
from telco.polarity import MODAL, QUOTED, bind, emit
from telco.relations import EXCEPT


def bound(text: str) -> bool:
    return bool(text.strip()) and count_tokens(text) <= 150


def claim(stem: str) -> tuple[str, bool] | None:
    outer = QUOTED.sub('""', stem)
    if EXCEPT.search(outer) or re.search(
        r"\b(?:never|cannot|neither|without|false|no)\b", outer, re.IGNORECASE
    ):
        return None
    count = len(re.findall(r"\b(?:not|incorrect)\b", outer, re.IGNORECASE))
    if count > 1:
        return None
    for pattern, neg in (
        (r'^It is incorrect to (?:give|supply) "([^"]+)" as ', True),
        (r'\b(?:is|does) not (?:equal )?"([^"]+)"\.?$', True),
        (r'^"([^"]+)" is (?:the|a) ', False),
        (r'\b(?:is|equals) "([^"]+)"(?: after unit conversion)?\.?$', False),
    ):
        m = re.search(pattern, stem, re.IGNORECASE)
        if m and int(neg) == count:
            return m[1], neg
    return None


def task(q: ChallengeQuestion, stem: str, value: str, mode: str) -> str:
    if q.options:
        return "Match the source value to the options. Letter only."
    proposed = claim(stem)
    if not proposed:
        return "Check the statement against the source. TRUE or FALSE?"
    word, negative = proposed
    if mode == "focus" and value:
        op = "different" if negative else "the same"
        return f"Source value: {value}\nProposed value: {word}\nAre they {op}? TRUE or FALSE?"
    return (
        "TRUE if the proposed value differs. FALSE if it matches."
        if negative
        else "TRUE if the proposed value matches. FALSE otherwise."
    )


def dual(stem: str, pair: tuple[str, str], q: ChallengeQuestion) -> str:
    if q.options:
        return "Check both sources. Letter only."
    values = [align(piece, text) for piece, text in zip(parts(stem), pair, strict=True)]
    evidence = ""
    if values[0] and values[1]:
        evidence = "".join(
            f"Source {i}: {a}. Claim {i}: {b}.\n"
            for i, (a, b) in enumerate((values[0], values[1]), 1)
        )
    return evidence + "Do BOTH pairs match exactly? Any mismatch means FALSE. TRUE or FALSE?"


@dataclass(frozen=True)
class Policy:
    mode: str

    def __post_init__(self) -> None:
        if self.mode not in {"base", "source", "focus", "binary"}:
            raise ValueError(self.mode)

    def choose(
        self, q: ChallengeQuestion, hits: list[SearchResult], cap: int
    ) -> tuple[str, Prompt]:
        if not hits:
            raise ValueError("No passages")
        stem = Reference.parse(q.question).stem
        if (
            not q.options
            and modal(stem, q.options)
            and quotient(stem)
            and len(MODAL.findall(bind(stem, [h.text for h in hits]))) == 1
        ):
            return "double", normalize(q, hits, cap)
        prior = policy("neg")(q, hits, cap)
        if self.mode == "base":
            return "eleven", prior
        if parts(stem):
            pair = pair_context(stem, hits)
            if pair:
                return "dual", emit(q, "\n".join(pair), dual(stem, pair, q), cap)
            return "eleven", prior
        selected = Column.find(stem, hits)
        if selected.state == "conflict":
            return "conflict", prior
        if selected.state == "scoped" and bound(selected.text):
            task_text = task(q, stem, selected.value, self.mode)
            hint = f"{selected.name}: {selected.value}\n"
            return "column", emit(
                q,
                selected.text,
                (hint if q.options or self.mode != "focus" else "") + task_text,
                cap,
            )
        text = measure(stem, hits, q.options)
        if bound(text):
            return "number", emit(q, text, task(q, stem, "", self.mode), cap)
        if (
            self.mode == "binary"
            and not q.options
            and not modal(stem, q.options)
            and claim(stem)
            and bound(context := body(prior, q))
        ):
            return "binary", emit(q, context, task(q, stem, "", self.mode), cap)
        return "eleven", prior

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        return self.choose(q, hits, cap)[1]

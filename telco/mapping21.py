import json
import re
from dataclasses import dataclass
from pathlib import Path

from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.generation import Generator
from telco.reliability import fingerprint
from telco.twenty import DEPENDENT, arrange

MODES = ("alpha", "short", "front", "last")
REFERENCE = re.compile(
    r"\b[A-E]\s*(?:&|\+|/|,)\s*[A-E]\b|\b(?:first|second|third|last) "
    r"(?:answer|option|choice)|\b(?:both|either|neither) [A-E]\b|"
    r"\b(?:choices?|options?|answers?)\s*[\[(]?[A-E]\b|\([A-E]\)",
    re.IGNORECASE,
)


def protected(q: Question) -> bool:
    values = {v.casefold().strip() for v in q.options.values()}
    return (
        not q.options
        or len(values) != len(q.options)
        or any(
            DEPENDENT.search(s) or REFERENCE.search(s) for s in (q.question, *q.options.values())
        )
    )


@dataclass(frozen=True)
class Layout:
    question: Question
    back: dict[str, str]

    @classmethod
    def make(cls, q: Question, mode: str, context: str) -> "Layout":
        if mode not in MODES:
            raise ValueError("Invalid mode")
        if protected(q):
            return cls(q, {k: k for k in (tuple(q.options) or ("TRUE", "FALSE"))})
        if mode == "short":
            items = sorted(q.options.items(), key=lambda x: (len(x[1]), x[1].casefold(), x[1]))
        else:
            items = arrange(q, mode, context)
        keys = sorted(q.options)
        options = dict(zip(keys, (v for _, v in items), strict=True))
        back = dict(zip(keys, (k for k, _ in items), strict=True))
        return cls(Question(q.id, q.question, options), back)

    def decode(self, raw: str) -> str:
        if raw not in self.back:
            raise ValueError("Unexpected model label")
        return self.back[raw]


@dataclass
class Mapped:
    model: Generator
    log: Path
    pending: tuple[Layout, str] | None = None

    def bind(self, layout: Layout, text: str) -> None:
        if self.pending is not None:
            raise ValueError("Unconsumed layout")
        self.pending = layout, self.model.render(text)

    def render(self, text: str) -> str:
        return self.model.render(text)

    def generate(self, rendered: str, labels: tuple[str, ...] = ()) -> str:
        if self.pending is None or self.pending[1] != rendered:
            raise ValueError("Unexpected request")
        layout = self.pending[0]
        if set(labels) != set(layout.back) or len(labels) != len(layout.back):
            raise ValueError("Label mismatch")
        self.pending = None
        raw = self.model.generate(rendered, tuple(layout.back))
        answer = layout.decode(raw)
        entry = {
            "id": layout.question.id,
            "raw": raw,
            "answer": answer,
            "mapping": layout.back,
            "digest": fingerprint(rendered),
        }
        with self.log.open("a") as out:
            print(json.dumps(entry), file=out)
        return answer

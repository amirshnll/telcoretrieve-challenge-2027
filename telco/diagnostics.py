from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum
from statistics import mean
from typing import TypedDict


class Outcome(StrEnum):
    CORRECT = "correct"
    UNSCORED = "unscored"
    RETRIEVAL = "retrieval"
    COMPRESSION = "compression"
    GENERATOR = "generator"
    UNKNOWN = "unknown"


ERRORS = (Outcome.RETRIEVAL, Outcome.COMPRESSION, Outcome.GENERATOR, Outcome.UNKNOWN)
GROUPS = ("all", "mc", "tf")


@dataclass(frozen=True)
class Evidence:
    doc: str
    text: str

    def contains(self, body: str) -> bool:
        return " ".join(self.text.split()) in " ".join(body.split())

    def preserved(self, context: str) -> bool:
        if self.contains(context):
            return True
        text = " ".join(self.text.split())
        first, space, rest = text.partition(" ")
        if first not in {"The", "An", "A"} or not space:
            return False
        return f" {first.lower()} {rest}" in " " + " ".join(context.split())

    def locate(
        self, question: str, prompt: str, ids: list[str], texts: list[str | None]
    ) -> tuple[int, int | None, bool | None]:
        if not self.text.strip() or not self.doc.strip():
            raise ValueError("Empty reference")
        source = ids.index(self.doc) + 1 if self.doc in ids else 0
        matches = [
            i
            for i, (doc, text) in enumerate(zip(ids, texts, strict=True), 1)
            if (text is not None and self.contains(text)) or (text is None and doc == self.doc)
        ]
        support = matches[0] if matches else None if None in texts else 0
        for marker in ("\n\nQuestion: ", "\n\n"):
            context, sep, _ = prompt.rpartition(marker + question)
            if sep:
                return source, support, self.preserved(context)
        return source, support, None


@dataclass(frozen=True)
class Case:
    id: str
    kind: str
    answer: str
    label: str | None
    tokens: int
    search_s: float | None
    generation_s: float | None
    source_rank: int | None
    support_rank: int | None
    retained: bool | None

    @property
    def outcome(self) -> Outcome:
        if self.label is None:
            return Outcome.UNSCORED
        if self.label == self.answer:
            return Outcome.CORRECT
        if self.retained:
            return Outcome.GENERATOR
        if self.retained is None or self.support_rank is None:
            return Outcome.UNKNOWN
        return Outcome.COMPRESSION if self.support_rank else Outcome.RETRIEVAL


class Stats(TypedDict):
    count: int
    scored: int
    correct: int | None
    errors: int | None
    accuracy_pct: float | None
    confusion: dict[str, dict[str, int]]
    error_count: dict[str, int | None]
    error_share_pct: dict[str, float | None]
    mean_tokens: float | None
    total_tokens: int
    token_efficiency_pct: float | None
    mean_search_s: float | None
    mean_generation_s: float | None
    source_hit_at_1_pct: float | None
    source_hit_at_5_pct: float | None
    support_hit_pct: float | None
    retained_pct: float | None
    prediction_counts: dict[str, int]


def percent(n: int, d: int) -> float | None:
    return 100 * n / d if d else None


def average(values: list[float]) -> float | None:
    return mean(values) if values else None


def stats(rows: list[Case]) -> Stats:
    matrix: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        if row.label is not None:
            matrix[row.label][row.answer] += 1
    counts = Counter(r.outcome for r in rows)
    scored = len(rows) - counts[Outcome.UNSCORED]
    correct = counts[Outcome.CORRECT]
    errors = scored - correct
    ranks = [r.source_rank for r in rows if r.source_rank is not None]
    supported = [r.support_rank for r in rows if r.support_rank is not None]
    retained = [r.retained for r in rows if r.retained is not None]
    tokens = sum(r.tokens for r in rows)
    return Stats(
        count=len(rows),
        scored=scored,
        correct=correct if scored else None,
        errors=errors if scored else None,
        accuracy_pct=percent(correct, scored),
        confusion={label: dict(values) for label, values in matrix.items()},
        error_count={k.value: counts[k] if scored else None for k in ERRORS},
        error_share_pct={k.value: percent(counts[k], errors) for k in ERRORS},
        mean_tokens=tokens / len(rows) if rows else None,
        total_tokens=tokens,
        token_efficiency_pct=percent(850 * len(rows), 850 * len(rows) + tokens),
        mean_search_s=average([r.search_s for r in rows if r.search_s is not None]),
        mean_generation_s=average([r.generation_s for r in rows if r.generation_s is not None]),
        source_hit_at_1_pct=percent(ranks.count(1), len(ranks)),
        source_hit_at_5_pct=percent(sum(0 < x <= 5 for x in ranks), len(ranks)),
        support_hit_pct=percent(sum(x > 0 for x in supported), len(supported)),
        retained_pct=percent(sum(retained), len(retained)),
        prediction_counts=dict(Counter(r.answer for r in rows)),
    )


def group(rows: list[Case], key: str) -> list[Case]:
    return [r for r in rows if key == "all" or r.kind == key]


def summarize(rows: list[Case]) -> dict[str, Stats]:
    return {key: stats(group(rows, key)) for key in GROUPS}


def paired(old: list[Case], new: list[Case]) -> dict[str, dict[str, int | float | None]]:
    index = {r.id: r for r in old}
    if len(index) != len(old) or len(old) != len(new) or set(index) != {r.id for r in new}:
        raise ValueError("Different or duplicate question IDs")
    if any((index[r.id].kind, index[r.id].label) != (r.kind, r.label) for r in new):
        raise ValueError("Different formats or labels")
    report: dict[str, dict[str, int | float | None]] = {}
    for key in GROUPS:
        rows = group(new, key)
        scored = [r for r in rows if r.label is not None]
        gained = sum(index[r.id].answer != r.label == r.answer for r in scored)
        lost = sum(index[r.id].answer == r.label != r.answer for r in scored)
        report[key] = {
            "count": len(rows),
            "changed": sum(index[r.id].answer != r.answer for r in rows),
            "gained": gained if scored else None,
            "lost": lost if scored else None,
            "accuracy_delta_pp": percent(gained - lost, len(scored)),
            "token_delta": sum(r.tokens - index[r.id].tokens for r in rows),
        }
    return report

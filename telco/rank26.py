from collections import defaultdict
from dataclasses import dataclass, replace

from telco.candidates import Candidate
from telco.ranking import Signals
from telco.signals26 import Need, inspect

PROFILES = ("balanced", "precision")
MODES = (
    *PROFILES,
    "fixed_weight",
    "fixed_depth",
    "no_clause",
    "no_table",
    "no_amount",
    "no_conflicts",
    "pure",
    "static",
)


@dataclass(frozen=True)
class Plan:
    weight: float
    depth: int


def plan(need: Need, entries: list[Candidate], mode: str) -> Plan:
    if mode not in MODES:
        raise ValueError(mode)
    lexical = need.kind == "table" or bool(need.anchors)
    numeric = need.kind == "numeric"
    weight = 0.32 if lexical else 0.48 if numeric else 0.72
    agreement = any(c.dense == c.sparse == 1 for c in entries)
    depth = 15 if lexical or (numeric and not agreement) else 5 if agreement else 10
    return Plan(
        0.65 if mode in ("fixed_weight", "static") else weight,
        5 if mode in ("fixed_depth", "static") else depth,
    )


class Ranking:
    def __init__(self, need: Need, entries: list[Candidate]) -> None:
        self.need = need
        self.entries = entries
        self.features = {c.doc: inspect(need, c.text) for c in entries}
        signals = replace(Signals.parse(need.stem), numbers=set(), anchors=(), table=False)
        self.coverage = {c.doc: signals.score(c.text) for c in entries}

    def boost(self, c: Candidate, mode: str) -> float:
        if mode == "static":
            return 0
        f = self.features[c.doc]
        value = 0.68 * self.coverage[c.doc]
        if mode != "no_clause":
            value += 0.19 * f.anchors + 0.24 * f.heading
        if mode != "no_table":
            value += 0.28 * min(f.rows, 2)
        if mode != "no_amount":
            value += 0.32 * f.numeric
        return value * (1.55 if mode == "precision" else 1)

    def shortlist(self, mode: str) -> list[Candidate]:
        config = plan(self.need, self.entries, mode)
        return sorted(
            self.entries, key=lambda c: (-60 * c.rrf(config.weight) - self.boost(c, mode), c.doc)
        )[: config.depth]

    def disagreements(self, entries: list[Candidate]) -> list[set[str]]:
        groups: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        for c in entries:
            for k, v in self.features[c.doc].facts:
                groups[k][v].add(c.doc)
        return [set().union(*values.values()) for values in groups.values() if len(values) > 1]

    def conflicts(self, entries: list[Candidate]) -> set[str]:
        return set().union(*self.disagreements(entries))

    def finish(self, entries: list[Candidate], mode: str) -> list[Candidate]:
        ordered = sorted(
            entries,
            key=lambda c: (-c.score - (0 if mode == "pure" else self.boost(c, mode)), c.doc),
        )
        unique: dict[str, Candidate] = {}
        for c in ordered:
            unique.setdefault(c.text, c)
        result = list(unique.values())[:5]
        if result and mode not in ("no_conflicts", "static"):
            top = result[0]
            values = dict(self.features[top.doc].facts)
            for c in unique.values():
                if any(k in values and values[k] != v for k, v in self.features[c.doc].facts):
                    if c not in result:
                        result[-1] = c
                    break
        return result

from collections import Counter
from dataclasses import dataclass

from telco.compare23 import paired
from telco.compare24 import paired_stats
from telco.compare26 import retrieval
from telco.compare28 import clustered
from telco.compare29 import confusion
from telco.decision26 import match
from telco.run30 import CONTROLS, NAMES
from telco.study19 import Panel, summary
from telco.validation import Result, compare, intervals

__all__ = ["Gate", "analyze", "confusion", "pairs", "repairs"]


@dataclass(frozen=True)
class Gate:
    official: bool
    original_and_rewrite: tuple[int, int]
    tf: tuple[int, int]
    mc_delta: tuple[int, int]
    tf_delta: tuple[int, int]
    both_delta: int
    previous: tuple[int, ...]
    evidence: tuple[int, int]

    polarity: tuple[int, int, int, int]

    def passed(self) -> bool:
        return (
            self.official
            and min(self.original_and_rewrite) > 184
            and min(self.tf) >= 93
            and min(*self.mc_delta, *self.tf_delta, self.both_delta) >= 0
            and len(self.previous) == 10
            and min(self.polarity) >= 0
            and min(self.evidence) >= 0
            and min(self.previous) >= 0
        )


def repairs(first: list[Result], base: list[Result], last: list[Result]) -> dict[str, int]:
    match(first, base)
    match(base, last)
    candidates = [
        (a, b, c)
        for a, b, c in zip(first, base, last, strict=True)
        if a.kind == "tf" and a.truth == "TRUE"
    ]
    missed = sum(a.correct and not b.correct for a, b, c in candidates)
    fixed = sum(a.correct and not b.correct and c.correct for a, b, c in candidates)
    return {
        "missed": missed,
        "fixed": fixed,
        "new": sum(b.correct and not c.correct for a, b, c in candidates),
        "remaining": missed - fixed,
    }


def pairs(left: Panel, right: Panel) -> dict[str, object]:
    result: dict[str, object] = {}
    for k in NAMES:
        a, b = left[k], right[k]
        totals = paired(a, b)
        print("paired", k, totals, flush=True)
        result[k] = {
            **totals,
            "family_bootstrap": clustered(a, b, left["30"], right["30"]),
            "to30": paired_stats(a, b, left["30"], right["30"]),
            "kinds": {
                kind: paired(
                    [x for x in a if x.kind == kind],
                    [x for x in b if x.kind == kind],
                )
                for kind in sorted({x.kind for x in a})
            },
            "sources": {
                topic: paired(
                    [x for x in a if x.topic == topic],
                    [x for x in b if x.topic == topic],
                )
                for topic in sorted({x.topic for x in a})
            },
        }
    return result


def analyze(panel: Panel) -> dict[str, object]:
    if set(panel) != set(NAMES):
        raise ValueError("Incomplete panel")
    report: dict[str, object] = {}
    for label, rows in panel.items():
        delta = compare(rows, panel["30"])
        report[label] = {
            **summary(rows),
            "confusion": confusion(rows),
            "retrieval": retrieval(rows),
            "kinds": {
                kind: summary([x for x in rows if x.kind == kind])
                for kind in sorted({x.kind for x in rows})
            },
            "sources": {
                key: {
                    **summary([x for x in rows if x.topic == key]),
                    **retrieval([x for x in rows if x.topic == key]),
                }
                for key in sorted({x.topic for x in rows})
            },
            "to30": {
                "gained": delta.gained,
                "lost": delta.lost,
                "p": delta.p_exact,
                "ci95": intervals(rows, panel["30"]),
            },
        }
        print(
            label,
            delta.old.correct,
            delta.old.n,
            round(delta.old.score, 4),
            delta.old.tokens / delta.old.n,
            delta.gained,
            delta.lost,
            flush=True,
        )
    misses: Counter[str] = Counter()
    for i, x in enumerate(panel["30"]):
        if not any(panel[k][i].correct for k in CONTROLS):
            misses["fixed" if x.correct else x.outcome] += 1
    report["shared"] = {"n": sum(misses.values()), "outcomes": misses}
    return report

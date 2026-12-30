from collections import Counter
from dataclasses import dataclass

from telco.compare23 import paired
from telco.compare24 import paired_stats
from telco.run25 import NAMES as CONTROLS
from telco.run26 import NAMES
from telco.study19 import Panel, summary
from telco.validation import Result, compare, intervals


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

    def passed(self) -> bool:
        return (
            self.official
            and min(self.original_and_rewrite) > 184
            and min(self.tf) >= 93
            and min(*self.mc_delta, *self.tf_delta, self.both_delta) >= 0
            and len(self.previous) == 2
            and min(self.evidence) >= 0
            and min(self.previous) >= 0
        )


def pairs(left: Panel, right: Panel) -> dict[str, object]:
    result: dict[str, object] = {}
    for k in NAMES:
        a, b = left[k], right[k]
        totals = paired(a, b)
        print("paired", k, totals, flush=True)
        result[k] = {
            **totals,
            "to26": paired_stats(a, b, left["26"], right["26"]),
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


def retrieval(rows: list[Result]) -> dict[str, float]:
    if not rows:
        raise ValueError("Empty evaluation")
    return {
        "mrr5": sum(1 / x.rank for x in rows if 1 <= x.rank <= 5) / len(rows),
        "doc5": sum(1 <= x.rank <= 5 for x in rows),
        "support5": sum(1 <= x.support <= 5 for x in rows),
    }


def analyze(panel: Panel) -> dict[str, object]:
    report: dict[str, object] = {}
    for label, rows in panel.items():
        delta = compare(rows, panel["26"])
        report[label] = {
            **summary(rows),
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
            "to26": {
                "gained": delta.gained,
                "lost": delta.lost,
                "p": delta.p_exact,
                "ci95": intervals(rows, panel["26"]),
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
    for i, x in enumerate(panel["26"]):
        if not any(panel[k][i].correct for k in CONTROLS):
            misses["fixed" if x.correct else x.outcome] += 1
    report["shared"] = {"n": sum(misses.values()), "outcomes": misses}
    return report

from collections import Counter
from dataclasses import dataclass

import numpy as np

from telco.compare23 import paired
from telco.compare24 import paired_stats
from telco.compare26 import retrieval
from telco.run27 import NAMES as CONTROLS
from telco.run28 import NAMES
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
            and len(self.previous) == 6
            and min(self.evidence) >= 0
            and min(self.previous) >= 0
        )


def clustered(
    a: list[Result], b: list[Result], x: list[Result], y: list[Result]
) -> dict[str, object]:
    for group in (b, x, y):
        compare(a, group)
    counts: Counter[str] = Counter()
    gains: Counter[str] = Counter()
    for r, s, t, u in zip(a, b, x, y, strict=True):
        counts[r.family] += 1
        gains[r.family] += int(t.correct and u.correct) - int(r.correct and s.correct)
    keys = sorted(counts)
    n = len(keys)
    sample = np.random.default_rng(280317).integers(0, n, (10000, n))
    numer = np.array([gains[k] for k in keys])[sample].sum(axis=1)
    denom = np.array([counts[k] for k in keys])[sample].sum(axis=1)
    bounds = [float(np.quantile(100 * numer / denom, p)) for p in (0.025, 0.975)]
    return {"families": n, "delta_pp": 100 * sum(gains.values()) / len(a), "ci95": bounds}


def pairs(left: Panel, right: Panel) -> dict[str, object]:
    result: dict[str, object] = {}
    for k in NAMES:
        a, b = left[k], right[k]
        totals = paired(a, b)
        print("paired", k, totals, flush=True)
        result[k] = {
            **totals,
            "family_bootstrap": clustered(a, b, left["28"], right["28"]),
            "to28": paired_stats(a, b, left["28"], right["28"]),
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
        delta = compare(rows, panel["28"])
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
            "to28": {
                "gained": delta.gained,
                "lost": delta.lost,
                "p": delta.p_exact,
                "ci95": intervals(rows, panel["28"]),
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
    for i, x in enumerate(panel["28"]):
        if not any(panel[k][i].correct for k in CONTROLS):
            misses["fixed" if x.correct else x.outcome] += 1
    report["shared"] = {"n": sum(misses.values()), "outcomes": misses}
    return report

from collections import Counter
from dataclasses import dataclass

from telco.cells24 import Association
from telco.compare23 import changes, paired
from telco.run23 import NAMES as CONTROLS
from telco.run24 import NAMES
from telco.study19 import Panel, summary
from telco.validation import Result, compare, intervals


@dataclass(frozen=True)
class Gate:
    official: bool
    original: int
    rewrite: int
    first: int
    second: int
    prior: tuple[int, ...]
    both: int

    def passed(self) -> bool:
        return (
            self.official
            and min(self.original, self.rewrite) > 184
            and 0 < min(self.first, self.second)
            and max(self.first, self.second) < 19000
            and len(self.prior) == 10
            and min(self.prior) >= 0
            and self.both >= 0
        )


def bindings(
    body: str, column: str, keys: tuple[str, str], values: tuple[str, str]
) -> bool:
    a, b = keys
    x, y = values
    return body.strip() in {
        Association(column, keys, values).render(),
        f"{column}: {a} = {x}; {b} = {y}",
    }


def paired_stats(
    a: list[Result], b: list[Result], first: list[Result], second: list[Result]
) -> dict[str, int | float]:
    compare(a, b)
    compare(first, second)
    compare(a, first)
    return changes(
        [x.correct and y.correct for x, y in zip(a, b, strict=True)],
        [x.correct and y.correct for x, y in zip(first, second, strict=True)],
    )


def pairs(left: Panel, right: Panel) -> dict[str, object]:
    result: dict[str, object] = {}
    for k in NAMES:
        a, b = left[k], right[k]
        totals = paired(a, b)
        print("paired", k, totals, flush=True)
        result[k] = {
            **totals,
            "to24": paired_stats(a, b, left["24"], right["24"]),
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
    report: dict[str, object] = {}
    for label, rows in panel.items():
        delta = compare(rows, panel["24"])
        report[label] = {
            **summary(rows),
            "kinds": {
                kind: summary([x for x in rows if x.kind == kind])
                for kind in sorted({x.kind for x in rows})
            },
            "sources": {
                key: summary([x for x in rows if x.topic == key])
                for key in sorted({x.topic for x in rows})
            },
            "to24": {
                "gained": delta.gained,
                "lost": delta.lost,
                "p": delta.p_exact,
                "ci95": intervals(rows, panel["24"]),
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
    for i, x in enumerate(panel["24"]):
        if not any(panel[k][i].correct for k in CONTROLS):
            misses["fixed" if x.correct else x.outcome] += 1
    report["shared"] = {"n": sum(misses.values()), "outcomes": misses}
    return report

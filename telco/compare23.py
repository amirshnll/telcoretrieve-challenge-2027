from collections import Counter

from telco.run23 import CONTROLS, NAMES
from telco.study19 import Panel, summary
from telco.validation import Result, compare, exact, intervals


def gate(
    valid: bool, history: list[int], fresh: int, alternate: int, both: int, style: int
) -> bool:
    return (
        valid
        and len(history) == 7
        and min(*history, fresh, alternate, style) >= 0
        and both > 0
    )


def changes(a: list[bool], b: list[bool]) -> dict[str, int | float]:
    if not a:
        raise ValueError("Empty group")
    gained = sum(y and not x for x, y in zip(a, b, strict=True))
    lost = sum(x and not y for x, y in zip(a, b, strict=True))
    return {"gained": gained, "lost": lost, "p": exact(gained, lost)}


def paired(a: list[Result], b: list[Result]) -> dict[str, int]:
    diff = compare(a, b)
    return {
        "n": len(a),
        "both": diff.old.correct - diff.lost,
        "same": len(a) - diff.changed,
        "original": diff.old.correct,
        "rewrite": diff.new.correct,
        "lost": diff.lost,
        "gained": diff.gained,
    }


def pairs(a: Panel, b: Panel) -> dict[str, object]:
    successes = {
        label: [x.correct and y.correct for x, y in zip(a[label], b[label], strict=True)]
        for label in NAMES
    }
    report: dict[str, object] = {}
    for label in NAMES:
        left, right = a[label], b[label]
        result = paired(left, right)
        detail = {}
        for topic in sorted({x.topic for x in left}):
            detail[topic] = paired(
                [x for x in left if x.topic == topic],
                [x for x in right if x.topic == topic],
            )
        report[label] = {
            **result,
            "sources": detail,
            "both_to23": changes(successes[label], successes["23"]),
        }
        print("paired", label, result, flush=True)
    return report


def analyze(panel: Panel) -> dict[str, object]:
    report: dict[str, object] = {}
    for label, rows in panel.items():
        delta = compare(rows, panel["23"])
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
            "to23": {
                "gained": delta.gained,
                "lost": delta.lost,
                "p": delta.p_exact,
                "ci95": intervals(rows, panel["23"]),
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
    for i, x in enumerate(panel["23"]):
        if not any(panel[k][i].correct for k in CONTROLS):
            misses["fixed" if x.correct else x.outcome] += 1
    report["shared"] = {"n": sum(misses.values()), "outcomes": misses}
    return report

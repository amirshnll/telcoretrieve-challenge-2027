import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from telco.audit12 import quality
from telco.reliability import Record
from telco.selection13 import adjusted
from telco.trial11 import errors
from telco.validation import Result, compare, describe, intervals

PHASES = ("9", "10", "11", "12", "13")
Panel = dict[str, list[Result]]
Summary = dict[str, dict[str, object]]


def summarize(group: Panel) -> Summary:
    if set(group) != set(PHASES):
        raise ValueError("Incomplete panel")
    result = {}
    for p in PHASES:
        rows = group[p]
        compare(group["9"], rows)
        stats = describe(rows)
        result[p] = {**asdict(stats), **errors(rows), "mean_tokens": mean(x.tokens for x in rows)}
    return result


def subset(group: Panel, mask: list[bool]) -> Panel:
    return {p: [x for x, m in zip(group[p], mask, strict=True) if m] for p in PHASES}


def partition(group: Panel, values: list[str]) -> dict[str, Summary]:
    return {k: summarize(subset(group, [v == k for v in values])) for k in sorted(set(values))}


def combine(left: Panel, right: Panel) -> Panel:
    return {
        p: [
            replace(x, key=f"{i}-{x.key}")
            for i, group in enumerate((left, right))
            for x in group[p]
        ]
        for p in PHASES
    }


def adjust(values: list[float]) -> list[float]:
    if len(values) != 4 or not all(0 <= v <= 1 for v in values):
        raise ValueError("Invalid comparisons")
    scores = [0.0] * 4
    peak = 0.0
    for i, k in enumerate(sorted(range(4), key=lambda j: values[j])):
        peak = min(1.0, max(peak, (4 - i) * values[k]))
        scores[k] = peak
    return scores


def compare_five(group: Panel) -> Summary:
    pairs = [compare(group[p], group["13"]) for p in PHASES[:-1]]
    corrected = adjust([x.p_exact for x in pairs])
    return {
        p: {
            "gained": x.gained,
            "lost": x.lost,
            "changed": x.changed,
            "pp": x.accuracy_pp,
            "score_delta": x.new.score - x.old.score,
            "tokens_delta": x.new.tokens - x.old.tokens,
            "exact": x.p_exact,
            "holm": a,
            "ci95": intervals(group[p], group["13"]),
        }
        for p, x, a in zip(PHASES[:-1], pairs, corrected, strict=True)
    }


def calibration(log: list[Record], rows: list[Result], alpha: float) -> Summary:
    if any(x.answer != r.label for x, r in zip(rows, log, strict=True)):
        raise ValueError("Inconsistent confidence")
    return {"raw": quality(log, rows), "scaled": quality(adjusted(log, rows, alpha), rows)}


def load(folder: Path, name: str) -> Panel:
    data = json.loads((folder / (name + ".json")).read_text())
    panel = {p: [Result(**x) for x in data["raw"][p]] for p in PHASES}
    if summarize(panel) != data["summary"]:
        raise ValueError("Invalid panel file")
    return panel

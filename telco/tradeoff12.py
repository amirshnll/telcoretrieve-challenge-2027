import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from telco.diagnose import Dataset
from telco.trial11 import errors
from telco.validation import Result, compare, describe, read


@dataclass(frozen=True)
class Point:
    correct: int
    tokens: int
    score: float
    fp: int

    @classmethod
    def from_rows(cls, rows: list[Result]) -> "Point":
        s = describe(rows)
        return cls(s.correct, s.tokens, s.score, errors(rows)["fp"])

    def dominates(self, other: "Point") -> bool:
        return (
            self.correct >= other.correct
            and self.score >= other.score
            and self.tokens <= other.tokens
            and (
                self.correct > other.correct
                or self.score > other.score
                or self.tokens < other.tokens
            )
        )


def frontier(points: dict[str, Point]) -> list[str]:
    return sorted(k for k, v in points.items() if not any(w.dominates(v) for w in points.values()))


def pick(points: dict[str, Point], base: Point) -> str:
    eligible = {k: v for k, v in points.items() if v.correct >= base.correct and v.fp <= base.fp}
    if not eligible:
        raise ValueError("No safe candidate")
    return max(
        frontier(eligible),
        key=lambda k: (
            eligible[k].score,
            eligible[k].correct,
            -eligible[k].tokens,
            k == "safe",
            k == "guard",
        ),
    )


def approve(
    new: Point, others: list[Point], general: Point, baseline: Point, deltas: list[float]
) -> bool:
    if len(others) != 3 or len(deltas) != 4:
        raise ValueError("Incomplete controls")
    return (
        all(new.correct >= x.correct and new.score >= x.score for x in others)
        and general.correct >= baseline.correct
        and general.fp <= baseline.fp
        and min(deltas) >= 0
    )


def refine(panels: list[tuple[Point, Point]]) -> bool:
    if len(panels) != 2:
        raise ValueError("Incomplete specialist comparison")
    return (
        all(b.correct >= a.correct for a, b in panels)
        and sum(b.score - a.score for a, b in panels) > 0
    )


def freeze(root: Path) -> None:
    practice = Dataset.load(root / "p10set/practice")
    base = read(practice, root / "p10dev9")
    scores = {}
    for mode in ("guard", "safe", "lean"):
        rows = read(practice, root / ("p12dev" + mode))
        compare(base, rows)
        scores[mode] = Point.from_rows(rows)
    extra = {}
    for bank, ref, out in (
        ("p11set/practice", "p11dev9", "p12verbs"),
        ("p11multi", "p11multi9", "p12multi"),
    ):
        data = Dataset.load(root / bank)
        extra[bank] = compare(read(data, root / ref), read(data, root / out))
    upgrades = []
    gains = {}
    for bank, first, second in (
        ("p11multi", "p12multi", "p12aligned"),
        ("p11set/practice", "p12verbs", "p12completed"),
    ):
        data = Dataset.load(root / bank)
        a, b = read(data, root / first), read(data, root / second)
        gains[bank] = compare(a, b)
        upgrades.append((Point.from_rows(a), Point.from_rows(b)))
    choice = pick(scores, Point.from_rows(base))
    result = {
        "choice": choice,
        "enhanced": refine(upgrades),
        "refinement": gains,
        "general_reference": Point.from_rows(base),
        "general_candidates": scores,
        "frontier": frontier(scores),
        "shared_specialists": extra,
        "release": (
            "Match or beat all three on primary accuracy and local score. Match or beat nine on"
            " general accuracy and false positives and on accuracy for prior nine, ten combined,"
            " eleven and rewrite panels."
        ),
        "inference": (
            "Exact McNemar tests with Holm adjustment over three primary comparisons. Paired 95%"
            " percentile intervals over 20000 family bootstrap draws. Other comparisons"
            " descriptive."
        ),
    }
    with (root / "p12decision.json").open("x") as stream:
        print(json.dumps(result, default=asdict, indent=2), file=stream)
    print(choice, scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    freeze(p.parse_args().root)

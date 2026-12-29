import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from telco.diagnose import Dataset
from telco.reconcile import Snapshot
from telco.stability import score_ceiling
from telco.validation import Result, compare, describe, read

DEVELOPMENT = ("dev9", "dev10", "short", "scope", "focus", "long", "reverse", "matrix")


def choose(
    focus: tuple[int, float],
    matrix: tuple[int, float],
    cost: tuple[int, float],
    negative: tuple[int, float],
) -> str:
    second = matrix > focus and matrix[1] >= focus[1]
    general = negative[0] > cost[0] and negative[1] >= cost[1]
    return ("full" if general else "matrix") if second else ("neg" if general else "focus")


def accepted(
    controls: list[tuple[float, float]],
    candidate: tuple[float, float],
    guards: list[float],
    valid: bool,
) -> bool:
    if len(controls) != 2 or len(guards) < 2:
        raise ValueError("Missing comparisons")
    acc, score = candidate
    return (
        valid
        and acc >= 80
        and min(guards) >= 0
        and all(acc >= a and score >= b for a, b in controls)
    )


def errors(rows: list[Result]) -> dict[str, int]:
    values: Counter[str] = Counter()
    for x in rows:
        if x.kind == "tf":
            if x.answer not in ("TRUE", "FALSE") or x.truth not in ("TRUE", "FALSE"):
                raise ValueError("Invalid binary case")
            values[("t" if x.correct else "f") + ("p" if x.answer == "TRUE" else "n")] += 1
    return {k: values[k] for k in ("tp", "tn", "fp", "fn")}


def persistence(groups: list[list[Result]]) -> dict[str, object]:
    if len(groups) < 2:
        raise ValueError("No controls")
    for test in groups[1:]:
        compare(groups[0], test)
    stable = []
    for cases in zip(*groups, strict=True):
        if all(not x.correct and x.retained and x.outcome == "generator" for x in cases):
            stable.append(cases[0])
    keys = {x.key for x in stable}
    masked = [
        r if r.key in keys else replace(r, answer=r.truth, outcome="correct") for r in groups[0]
    ]
    return {
        "persistent_generator": len(keys),
        "families": len({x.family for x in stable}),
        "ceiling": score_ceiling(masked)["generator"],
        "binary": errors(stable),
    }


def fidelity(a: str, b: str) -> bool:
    return Counter(a.splitlines()) == Counter(b.splitlines())


def select(root: Path) -> dict[str, object]:
    bank = Dataset.load(root / "p11set/practice")
    trials = {name: read(bank, root / ("p11" + name)) for name in DEVELOPMENT}
    data = Dataset.load(root / "p10set/practice")
    control = read(data, root / "p10dev9")
    cost = read(data, root / "p11cost")
    neg = read(data, root / "p11neg")
    paired = compare(cost, neg)
    link = Dataset.load(root / "p10probes")
    table = compare(read(link, root / "p10challenge9"), read(link, root / "p11link"))
    if table.lost or not table.gained:
        raise ValueError("Failed link transfer")

    def score(rows: list[Result]) -> tuple[int, float]:
        s = describe(rows)
        return s.correct, s.score

    mode = choose(*[score(x) for x in (trials["focus"], trials["matrix"], cost, neg)])
    a, b, c = [Snapshot.load(root / ("p11" + k)) for k in ("focus", "long", "reverse")]
    expanded = flipped = 0
    for x, y, z in zip(a, b, c, strict=True):
        if not (
            x.ids == y.ids == z.ids
            and x.texts == y.texts == z.texts
            and fidelity(y.prompt, z.prompt)
        ):
            raise ValueError("Evidence drift")
        expanded += int(x.prompt != y.prompt)
        flipped += int(y.prompt != z.prompt)
    return {
        "mode": mode,
        "practical_rule": (
            "Match or beat both controls in primary accuracy and score, clear 80 percent, no"
            " accuracy loss against phase nine on the previous two panels or rewordings."
        ),
        "tuning_rule": (
            "Require persistent supported errors across at least ten development families with a"
            " clustered lower bound above five percent and independent confirmation before"
            " considering a training run."
        ),
        "trials": {
            k: {"summary": asdict(describe(v)), "binary": errors(v)} for k, v in trials.items()
        },
        "length": compare(trials["focus"], trials["long"]),
        "order": compare(trials["long"], trials["reverse"]),
        "expanded": expanded,
        "flipped": flipped,
        "retrieval": compare(control, cost),
        "negation": paired,
        "links": table,
        "persistent": persistence(
            [
                trials[k]
                for k in ("dev9", "dev10", "short", "scope", "focus", "long", "reverse", "matrix")
            ]
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = select(args.root)
    with args.out.open("x") as stream:
        print(json.dumps(result, default=asdict, indent=2), file=stream)
    print(result["mode"], result["persistent"])

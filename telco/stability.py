import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import TypedDict

import numpy as np

from telco.assessment import compare_retrieval
from telco.context_report import unpack
from telco.diagnose import Dataset
from telco.lab import restore, rotate
from telco.reconcile import Snapshot
from telco.validation import Result, compare, intervals, read


class Limit(TypedDict):
    count: int
    rate_pct: float
    max_score_gain: float
    interval95: tuple[float, float]


def score_ceiling(rows: list[Result]) -> dict[str, Limit]:
    if not rows:
        raise ValueError("No observations")
    families: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    stages = ("retrieval", "compression", "generator")
    for x in rows:
        counts = families[x.family]
        counts[0] += 1
        if not x.correct:
            counts[1 + stages.index(x.outcome)] += 1
    matrix = np.array(list(families.values()))
    rng = np.random.default_rng(2027)
    size = len(matrix)
    boot = rng.multinomial(size, [1 / size] * size, 20000) @ matrix
    result: dict[str, Limit] = {}
    for idx, stage in enumerate(stages, 1):
        n = int(matrix[:, idx].sum())
        rates = 100 * boot[:, idx] / boot[:, 0]
        low = np.quantile(rates, 0.025)
        high = np.quantile(rates, 0.975)
        result[stage] = {
            "count": n,
            "rate_pct": 100 * n / len(rows),
            "interval95": (float(low), float(high)),
            "max_score_gain": 70 * n / len(rows),
        }
    return result


def summarize(
    rows: list[Result], rotations: list[list[str]], moved: list[str]
) -> dict[str, object]:
    n = len(rows)
    if not n or len(rotations) != 3 or any(len(x) != n for x in [*rotations, moved]):
        raise ValueError("Invalid trial sizes")
    counts: Counter[str] = Counter()
    changed = [0] * 3
    correct = [0] * 3
    for i, r in enumerate(rows):
        choices = [v[i] for v in rotations]
        if r.kind == "mc":
            counts["mc"] += 1
            counts["order_unstable"] += int(len({r.answer, *choices}) > 1)
            for k, answer in enumerate(choices):
                correct[k] += int(answer == r.truth)
                changed[k] += int(answer != r.answer)
        elif any(a != r.answer for a in choices):
            raise ValueError("Unmodified binary response changed")
        counts["layout_changes"] += int(moved[i] != r.answer)
        counts["layout_gain"] += int(moved[i] == r.truth and not r.correct)
        counts["layout_loss"] += int(moved[i] != r.truth and r.correct)
        if r.truth not in {r.answer, moved[i], *choices}:
            counts["persistent_errors"] += 1
            if r.outcome == "generator":
                counts["stable_generator_errors"] += 1
    return {
        "count": n,
        "rotated_correct": correct,
        "rotation_changes": changed,
        **{
            k: counts[k]
            for k in (
                "mc",
                "order_unstable",
                "layout_changes",
                "layout_gain",
                "layout_loss",
                "persistent_errors",
                "stable_generator_errors",
            )
        },
    }


def measure(root: Path, phase: str) -> dict[str, object]:
    data = Dataset.load(root / "p9set/practice")
    base = root / ("p9fix" if phase == "9" else "p10checkprior")
    old = read(data, base)
    shots = Snapshot.load(base)
    trials = []
    context_changes = []
    for i in (1, 2, 3):
        run = root / f"p10rot{phase}{i}"
        compare_retrieval(base / "trace.jsonl", run / "trace.jsonl")
        altered = Dataset.load(run / "variant")
        results = read(altered, run)
        answers = []
        different = 0
        for q, a, b, x, y in zip(
            data.questions, altered.questions, results, shots, Snapshot.load(run), strict=True
        ):
            if a != rotate(q, i) or restore(q, a, b.truth) != data.labels[q.id]:
                raise ValueError("Bad permutation")
            answers.append(restore(q, a, b.answer))
            different += int(
                x.prompt.partition("Passages:\n")[2].rpartition("\n\nQuestion: " + q.question)[0]
                != y.prompt.partition("Passages:\n")[2].rpartition("\n\nQuestion: " + q.question)[0]
            )
        trials.append(answers)
        context_changes.append(different)
    layout = root / f"p10front{phase}"
    compare_retrieval(base / "trace.jsonl", layout / "trace.jsonl")
    moved = read(data, layout)
    for q, x, y in zip(data.questions, shots, Snapshot.load(layout), strict=True):
        unpack(y.prompt, q.question, 150)
        if sorted(x.prompt.split()) != sorted(y.prompt.split()):
            raise ValueError("Content drift")
    return {
        **summarize(old, trials, [r.answer for r in moved]),
        "rotation_context_changes": context_changes,
        "placement": compare(old, moved),
        "placement_interval": intervals(old, moved),
    }


if __name__ == "__main__":
    from dataclasses import asdict

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = {name: measure(args.root, name) for name in ("9", "10")}
    with args.out.open("x") as stream:
        print(json.dumps(result, default=asdict, indent=2), file=stream)
    print(result)

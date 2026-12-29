import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from math import comb
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from open_telco_rag.types import SearchResult

from telco.context_report import unpack
from telco.diagnose import DATABASE, Dataset
from telco.structure import structured


@dataclass(frozen=True)
class Result:
    key: str
    family: str
    topic: str
    kind: str
    truth: str
    answer: str
    tokens: int
    rank: int
    support: int
    retained: bool
    outcome: str

    @property
    def correct(self) -> bool:
        return self.truth == self.answer


@dataclass(frozen=True)
class Summary:
    n: int
    correct: int
    tokens: int
    accuracy: float
    efficiency: float
    score: float
    first: int
    five: int
    supported: int
    retained: int
    errors: dict[str, int]


@dataclass(frozen=True)
class Paired:
    old: Summary
    new: Summary
    gained: int
    lost: int
    changed: int
    accuracy_pp: float
    p_exact: float


def exact(a: int, b: int) -> float:
    return min(1.0, 2 * sum(comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b))


def describe(rows: list[Result]) -> Summary:
    n = len(rows)
    correct = sum(r.correct for r in rows)
    tokens = sum(r.tokens for r in rows)
    acc = 100 * correct / n
    efficiency = 100 * 850 * n / (850 * n + tokens)
    return Summary(
        n,
        correct,
        tokens,
        acc,
        efficiency,
        0.7 * acc + 0.3 * efficiency,
        sum(r.rank == 1 for r in rows),
        sum(1 <= r.rank <= 5 for r in rows),
        sum(r.support > 0 for r in rows),
        sum(r.retained for r in rows),
        dict(Counter(r.outcome for r in rows if not r.correct)),
    )


def compare(old: list[Result], new: list[Result]) -> Paired:
    if not old or len({r.key for r in old}) != len(old):
        raise ValueError("Duplicate or missing data")
    gained = lost = changed = 0
    for a, b in zip(old, new, strict=True):
        if (a.key, a.truth, a.kind, a.topic, a.family) != (
            b.key,
            b.truth,
            b.kind,
            b.topic,
            b.family,
        ):
            raise ValueError("Different tasks")
        gained += int(b.correct and not a.correct)
        lost += int(a.correct and not b.correct)
        changed += int(a.answer != b.answer)
    return Paired(
        describe(old),
        describe(new),
        gained,
        lost,
        changed,
        100 * (gained - lost) / len(old),
        exact(gained, lost),
    )


def intervals(
    old: list[Result], new: list[Result], draws: int = 20000
) -> dict[str, tuple[float, float]]:
    compare(old, new)
    families: dict[str, list[int]] = defaultdict(lambda: [0] * 5)
    for a, b in zip(old, new, strict=True):
        row = families[a.family]
        row[0] += 1
        row[1] += int(a.correct)
        row[2] += int(b.correct)
        row[3] += a.tokens
        row[4] += b.tokens
    matrix = np.array(list(families.values()))
    rng = np.random.default_rng(2027)
    weights = rng.multinomial(len(matrix), [1.0 / len(matrix)] * len(matrix), size=draws)
    n, ca, cb, ta, tb = (weights @ matrix).T
    acc = 100 * (cb - ca) / n
    score = 0.7 * acc + 30 * 850 * n * (1 / (850 * n + tb) - 1 / (850 * n + ta))
    return {
        key: (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975)))
        for key, x in {
            "accuracy_pp": acc,
            "score": score,
            "token_savings_pct": 100 * (ta - tb) / ta,
        }.items()
    }


def chart(groups: dict[str, Paired], path: Path) -> None:
    navy, teal = "#183750", "#00796B"
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.69, bottom=0.22, wspace=0.57)
    fig.text(
        0.04, 0.88, "TelcoRetrieve   /   Frozen validation", size=19, weight="bold", color=navy
    )
    fig.text(
        0.04,
        0.79,
        "Earlier pipeline in navy     •     Guarded 150 in teal     •     Synthetic data only",
        size=11,
        color=navy,
    )
    for ax, metric, title in zip(
        axes,
        ("accuracy", "tokens", "score"),
        ("Accuracy (%)", "Mean prompt tokens", "Local score"),
        strict=True,
    ):
        for offset, color in ((-0.17, navy), (0.17, teal)):
            series = [
                groups[k].old if offset < 0 else groups[k].new for k in ("main", "close", "rewrite")
            ]
            vals = [r.tokens / r.n if metric == "tokens" else getattr(r, metric) for r in series]
            bars = ax.barh([i + offset for i in range(3)], vals, height=0.3, color=color)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9, color=navy)
        ax.set_yticks(range(3), ["Holdout", "Close", "Reworded"])
        ax.set_xlim(0, ax.get_xlim()[1] * 1.23)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", color=navy)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.text(
        0.04,
        0.065,
        "Close and reworded questions share the same 32 facts. These two tests are separate from"
        " the 200-question holdout.",
        color=navy,
        fontsize=10,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def read(dataset: Dataset, run: Path) -> list[Result]:
    references = (dataset.source.parent / "provenance.jsonl").read_text().splitlines()
    items = []
    for case, line in zip(dataset.cases(run, DATABASE), references, strict=True):
        ref = json.loads(line)
        if (
            case.id != ref["ID"]
            or not case.label
            or case.retained is None
            or case.support_rank is None
            or case.source_rank is None
        ):
            raise ValueError(f"Unverified case {case.id}")
        items.append(
            Result(
                case.id.split("-")[-1],
                ref["spec"].split("-")[0],
                ref["kind"],
                case.kind,
                case.label,
                case.answer,
                case.tokens,
                case.source_rank,
                case.support_rank,
                case.retained,
                case.outcome.value,
            )
        )
    stats = describe(items)
    official = json.loads((run / "score.json").read_text())
    if (
        abs(stats.score - official["overall"]) > 1e-8
        or stats.tokens != official["tokens"]
        or stats.n != official["calls"]
    ):
        raise ValueError("Score validation failed")
    return items


def check_inputs(data: Dataset, control: Path, guard: Path) -> dict[str, int]:
    same = changed = peak = 0
    before = (control / "trace.jsonl").read_text().splitlines()
    after = (guard / "trace.jsonl").read_text().splitlines()
    for q, a, b in zip(data.questions, before, after, strict=True):
        x, y = json.loads(a), json.loads(b)
        if (
            q.id != x["id"]
            or q.id != y["id"]
            or x["evidence"] != y["evidence"]
            or x["retrieved_texts"] != y["retrieved_texts"]
        ):
            raise ValueError(f"Different retrieval at {q.id}")
        sample = unpack(y["input_prompt"], q.question, 150)
        if sample.shell != unpack(x["input_prompt"], q.question, 4096).shell:
            raise ValueError("Instruction change")
        changed += int(x["input_prompt"] != y["input_prompt"])
        peak = max(peak, sample.context)
        hits = [
            SearchResult(t, 0, {}, d)
            for t, d in zip(y["retrieved_texts"], y["evidence"], strict=True)
        ]
        same += int(structured(150)(q, hits, 4096).input_prompt == y["input_prompt"])
    return {
        "n": len(after),
        "changed_prompts": changed,
        "peak_evidence": peak,
        "structured_same": same,
    }


def report(r: Path, out: Path) -> None:
    h = Dataset.load(r / "bank04/holdout")
    old = read(h, r / "independent200")
    new = read(h, r / "p7guard150")
    direct = read(h, r / "p7direct")
    groups = {
        "main": compare(old, new),
        "control": compare(direct, new),
        "prior_to_direct": compare(old, direct),
    }
    clean = json.loads((r / "p7audit.json").read_text())["issues"]
    for k in ("mc", "tf", "quantity", "field", "actor", "definition", "unflagged", "flagged"):

        def subset(items: list[Result], k: str = k) -> list[Result]:
            return [
                x
                for x in items
                if k in (x.kind, x.topic, "flagged" if "holdout-" + x.key in clean else "unflagged")
            ]

        groups[k] = compare(subset(old), subset(new))
    values: dict[str, list[Result]] = {"main_old": old, "main_new": new, "control": direct}
    checks = {"main": check_inputs(h, r / "p7direct", r / "p7guard150")}
    for mode in ("close", "rewrite"):
        dataset = Dataset.load(r / "p7pairs" / mode)
        for version in ("old", "new"):
            values[mode + "_" + version] = read(dataset, r / ("p7" + version + mode))
        groups[mode] = compare(values[mode + "_old"], values[mode + "_new"])
        if mode == "rewrite":
            baseline = read(dataset, r / "p7directrewrite")
            groups["rewrite_control"] = compare(baseline, values["rewrite_new"])
            checks["rewrite"] = check_inputs(dataset, r / "p7directrewrite", r / "p7newrewrite")
    for version in ("old", "new"):
        groups["wording_" + version] = compare(
            values["close_" + version], values["rewrite_" + version]
        )
    for key, pair in groups.items():
        print(
            key,
            pair.old.correct,
            pair.new.correct,
            pair.gained,
            pair.lost,
            pair.p_exact,
            pair.new.errors,
        )
    ci = intervals(old, new)
    print(ci, checks)
    out.mkdir()
    (out / "validation.json").write_text(
        json.dumps(
            {"groups": groups, "paired_bootstrap_95": ci, "checks": checks},
            default=asdict,
            indent=2,
        )
        + "\n"
    )
    chart(groups, out / "validation.png")
    with (out / "paired.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "set",
                "id",
                "family",
                "topic",
                "format",
                "label",
                "previous",
                "candidate",
                "previous_tokens",
                "candidate_tokens",
                "previous_stage",
                "candidate_stage",
                "flags",
            ]
        )
        for task in ("main", "close", "rewrite"):
            for a, b in zip(values[task + "_old"], values[task + "_new"], strict=True):
                key = ("holdout" if task == "main" else task) + "-" + a.key
                writer.writerow(
                    [
                        task,
                        key,
                        a.family,
                        a.topic,
                        a.kind,
                        a.truth,
                        a.answer,
                        b.answer,
                        a.tokens,
                        b.tokens,
                        a.outcome,
                        b.outcome,
                        " ".join(clean.get(key, {}).get("flags", [])),
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.runs, args.out)

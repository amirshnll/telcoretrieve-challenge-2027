import argparse
import csv
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from matplotlib import pyplot as plt

from telco.assessment import group
from telco.diagnose import Dataset
from telco.prefix_audit import audit_pair, tags
from telco.validation import Paired, Result, compare, intervals, read

PAIRS = {
    "natural": ("p9set/natural", "p9natural8", "p9natural9"),
    "blind8": ("p8bank3/blind", "p8blindrun", "p9blind"),
    "holdout": ("bank04/holdout", "p8holdout", "p9holdout"),
    "close": ("p7pairs/close", "p8close", "p9close"),
    "rewrite": ("p7pairs/rewrite", "p8rewrite", "p9rewrite"),
}


def promote(main: list[Paired], rewrite: Paired, tokens: int, n: int) -> bool:
    if len(main) != 3 or n <= 0 or tokens <= 0:
        raise ValueError("Incomplete decision")
    return (
        tokens < 130 * n
        and rewrite.accuracy_pp >= 0
        and all(p.accuracy_pp >= 0 and p.new.score >= p.old.score for p in main)
    )


def verify_keys(keys: set[str], wanted: set[str]) -> None:
    if not wanted or not wanted <= keys:
        raise ValueError("Unknown or empty subset")


def subset(old: list[Result], new: list[Result], keys: set[str]) -> Paired:
    compare(old, new)
    verify_keys({x.key for x in old}, keys)
    return compare([x for x in old if x.key in keys], [x for x in new if x.key in keys])


def figure(groups: dict[str, Paired], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.9))
    fig.subplots_adjust(left=0.139, right=0.977, top=0.75, bottom=0.15, wspace=0.16)
    navy, teal = "#183750", "#00796B"
    fig.text(
        0.04, 0.895, "TelcoRetrieve   /   Phase 9 evaluation", color=navy, weight="bold", size=19
    )
    fig.text(0.04, 0.83, "Phase 8", color=navy, weight="bold", size=12)
    fig.text(0.106, 0.83, "Phase 9", color=teal, weight="bold", size=12)
    fig.text(
        0.2, 0.83, "Synthetic Release 19 questions     /     Local scores only", color=navy, size=11
    )
    for i, axis in enumerate(axes):
        for offset, color in ((-0.17, navy), (0.17, teal)):
            points = [p.old if offset < 0 else p.new for p in groups.values()]
            values = [(p.accuracy, p.tokens / p.n, p.score)[i] for p in points]
            bars = axis.barh(
                [j + offset for j in range(len(values))], values, height=0.29, color=color
            )
            axis.bar_label(bars, fmt="%.2f", padding=5, fontsize=9, color=navy)
        axis.set_yticks(range(len(groups)), list(groups) if not i else [""] * len(groups))
        axis.invert_yaxis()
        axis.set_xticks([])
        axis.set_xlim(0, axis.get_xlim()[1] * 1.23)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0)
        axis.set_title(
            ("Accuracy (%)", "Mean prompt tokens", "Local score")[i], color=navy, loc="left"
        )
    fig.text(
        0.04,
        0.05,
        "Fresh 200 is the primary comparison. Close and reworded share 32 facts. Test.csv has no"
        " answer key and is excluded.",
        color=navy,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def slices(data: Dataset, old: list[Result], new: list[Result]) -> dict[str, Paired]:
    groups = defaultdict(set)
    for q, r in zip(data.questions, old, strict=True):
        if q.id.split("-")[-1] != r.key:
            raise ValueError("Question drift")
        for tag in tags(q.question, data.references[q.id].text):
            groups[tag].add(r.key)
    return {k: subset(old, new, keys) for k, keys in sorted(groups.items())}


def report(root: Path, out: Path) -> None:
    out.mkdir()
    report_data: dict[str, object] = {}
    charts = {}
    with (out / "changes.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sample",
                "id",
                "family",
                "topic",
                "kind",
                "correct8",
                "correct9",
                "tokens8",
                "tokens9",
                "outcome8",
                "outcome9",
                "retained8",
                "retained9",
                "support8",
                "support9",
            ]
        )
        for name, (source, left, right) in PAIRS.items():
            dataset = Dataset.load(root / source)
            a, b = root / left, root / right
            old, new = read(dataset, a), read(dataset, b)
            grouped = group(old, new)
            result = grouped["all"]
            charts[name] = result
            audit = audit_pair(dataset, a, b)
            section: dict[str, object] = {
                "paired": grouped,
                "slices": slices(dataset, old, new),
                "bootstrap_95": intervals(old, new),
                "audit": audit,
                "seconds": [
                    json.loads((p / "metrics.json").read_text())["seconds"] for p in (a, b)
                ],
            }
            if name == "natural":
                warnings = json.loads((root / "p9natural.audit.json").read_text())["ids"]
                verify_keys({q.id for q in dataset.questions}, set(warnings))
                keys = {q.id.split("-")[-1] for q in dataset.questions if q.id not in warnings}
                section["unflagged"] = subset(old, new, keys)
            report_data[name] = section
            print(
                name,
                result.old.correct,
                result.new.correct,
                result.new.score,
                result.new.tokens,
                result.new.errors,
                audit["prefix_mismatch"],
                flush=True,
            )
            for q, x, y in zip(dataset.questions, old, new, strict=True):
                writer.writerow(
                    [
                        name,
                        q.id,
                        x.family,
                        x.topic,
                        x.kind,
                        x.correct,
                        y.correct,
                        x.tokens,
                        y.tokens,
                        x.outcome,
                        y.outcome,
                        x.retained,
                        y.retained,
                        x.support,
                        y.support,
                    ]
                )
    official = Dataset.load(root / "../data/Test.csv")
    before, after = root / "p8public", root / "p9public"
    stats = audit_pair(official, before, after)
    totals = [json.loads((p / "metrics.json").read_text()) for p in (before, after)]
    for p, m in zip((before, after), totals, strict=True):
        if (
            m["tokens"] != json.loads((p / "audit.json").read_text())["tokens"]
            or m["count"] != len(official.questions)
            or m["accuracy"] is not None
        ):
            raise ValueError("Invalid unlabelled evaluation")
    report_data["official"] = {"audit": stats, "metrics": totals}
    report_data["promote"] = promote(
        [charts[k] for k in ("natural", "blind8", "holdout")],
        charts["rewrite"],
        totals[1]["tokens"],
        len(official.questions),
    )
    print("official", stats, report_data["promote"], flush=True)
    (out / "evaluation.json").write_text(json.dumps(report_data, default=asdict, indent=2) + "\n")
    labels = ["Fresh 200", "Phase 8 blind 200", "Holdout 200", "Close 32", "Reworded 32"]
    figure(dict(zip(labels, charts.values(), strict=True)), out / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.root, args.output)

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

from matplotlib import pyplot as plt

from telco.assessment import group
from telco.audit import audit
from telco.balanced import prompt as previous
from telco.candidates import Reference
from telco.diagnose import Dataset
from telco.phase9 import slices, subset
from telco.reconcile import Snapshot, verify_prompt
from telco.relations import secondary
from telco.stability import score_ceiling
from telco.tenth import select
from telco.validation import Paired, Result, compare, intervals, read

PAIRS = {
    "blind": ("p10set/blind", "p10oldblind", "p10blind"),
    "reserve": ("p10set/reserve", "p10oldreserve", "p10reserve"),
    "prev9": ("p9set/natural", "p9natural9", "p10prev9"),
    "prev8": ("p8bank3/blind", "p9blind", "p10prev8"),
    "holdout": ("bank04/holdout", "p9holdout", "p10holdout"),
    "close": ("p7pairs/close", "p9close", "p10close"),
    "rewrite": ("p7pairs/rewrite", "p9rewrite", "p10rewrite"),
    "limits": ("p9limits", "p9limits9", "p10limits"),
}
REPLAY = {"prev9", "prev8", "holdout"}


def decide(main: list[Paired], rewrite: Paired, cost: float) -> bool:
    if len(main) != 5:
        raise ValueError("Incomplete comparison")
    return (
        110 <= cost <= 120
        and rewrite.accuracy_pp >= 0
        and all(p.accuracy_pp >= 0 and p.new.score >= p.old.score for p in main)
    )


def pooled(groups: dict[str, list[Result]]) -> list[Result]:
    return [replace(x, key=name + "-" + x.key) for name, rows in groups.items() for x in rows]


def check_prefix(a: Snapshot, b: Snapshot) -> bool:
    return a.key == b.key and a.ids[:5] == b.ids[:5] and a.texts[:5] == b.texts[:5]


def figure(groups: dict[str, Paired], out: Path) -> None:
    navy, green = "#173651", "#007961"
    fig, axes = plt.subplots(1, 3, figsize=(14, 7.8))
    fig.subplots_adjust(left=0.16, right=0.98, top=0.81, bottom=0.12, wspace=0.15)
    fig.text(
        0.04, 0.92, "TelcoRetrieve   /   Phase 10 evaluation", size=19, weight="bold", color=navy
    )
    fig.text(0.04, 0.866, "Phase 9", weight="bold", color=navy, size=12)
    fig.text(0.112, 0.866, "Phase 10", weight="bold", color=green, size=12)
    fig.text(
        0.21, 0.866, "Synthetic Release 19 questions    •    Local scores only", color=navy, size=11
    )
    for i, axis in enumerate(axes):
        for offset, color in ((-0.17, navy), (0.17, green)):
            data = [p.old if offset < 0 else p.new for p in groups.values()]
            values = [(p.accuracy, p.tokens / p.n, p.score)[i] for p in data]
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
        "Rows 1 and 2 form the new 200. Rows 3 to 5 reuse ranked evidence. The final three"
        " diagnostics share facts.",
        color=navy,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


def reconcile(data: Dataset, left: Path, right: Path, replayed: bool) -> dict[str, object]:
    runs = [audit(data.source, p) for p in (left, right)]
    a, b = Snapshot.load(left), Snapshot.load(right)
    different = changed = prefix = extra_a = extra_b = eligible = 0
    peak_a = peak_b = 0
    for q, x, y in zip(data.questions, a, b, strict=True):
        peak_a = max(peak_a, verify_prompt(q, x, previous))
        peak_b = max(peak_b, verify_prompt(q, y, select(42)))
        allowed = secondary(Reference.parse(q.question).stem)
        eligible += int(allowed)
        different += int(x.prompt != y.prompt)
        changed += int(x.answer != y.answer)
        prefix += int(not check_prefix(x, y))
        extra_a += int(len(x.ids) > 5)
        extra_b += int(len(y.ids) > 5 and allowed)
        if replayed and (x.ids != y.ids or x.texts != y.texts):
            raise ValueError(f"Different replay source {q.id}")
    return {
        "runs": runs,
        "paired": len(a),
        "prompt_changes": different,
        "answer_changes": changed,
        "prefix_mismatch": prefix,
        "supplemented": [extra_a, extra_b],
        "eligible": eligible,
        "peak_context": [peak_a, peak_b],
        "replayed": replayed,
    }


def actual(data: Dataset, folder: Path, replayed: bool) -> list[Result]:
    original = read(data, folder)
    if not replayed:
        return original
    result = []
    for q, x in zip(data.questions, original, strict=True):
        if secondary(Reference.parse(q.question).stem):
            result.append(x)
            continue
        outcome = x.outcome
        if not x.correct and not x.retained and x.support > 5:
            outcome = "retrieval"
        result.append(
            replace(
                x,
                rank=x.rank if x.rank <= 5 else 0,
                support=x.support if x.support <= 5 else 0,
                outcome=outcome,
            )
        )
    return result


def report(root: Path, out: Path) -> None:
    out.mkdir()
    records: dict[str, object] = {}
    flags = json.loads((root / "p10valid.json").read_text())["flags"]
    before: dict[str, list[Result]] = {}
    after: dict[str, list[Result]] = {}
    charts: dict[str, Paired] = {}
    with (out / "changes.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sample",
                "id",
                "family",
                "topic",
                "kind",
                "correct9",
                "correct10",
                "tokens9",
                "tokens10",
                "stage9",
                "stage10",
                "retained9",
                "retained10",
                "support9",
                "support10",
            ]
        )
        for name, (bank, left, right) in PAIRS.items():
            dataset = Dataset.load(root / bank)
            control, candidate = root / left, root / right
            old = actual(dataset, control, False)
            new = actual(dataset, candidate, name in REPLAY)
            if name in {"blind", "reserve"}:
                before[name] = old
                after[name] = new
            paired = group(old, new)
            p = paired["all"]
            charts[name] = p
            info = reconcile(dataset, control, candidate, name in REPLAY)
            section: dict[str, object] = {
                "paired": paired,
                "bootstrap95": intervals(old, new),
                "cohorts": slices(dataset, old, new),
                "audit": info,
                "error_ceiling": score_ceiling(new),
                "seconds": [
                    json.loads((d / "metrics.json").read_text())["seconds"]
                    for d in (control, candidate)
                ],
            }
            records[name] = section
            print(
                name,
                p.old.correct,
                p.new.correct,
                p.gained,
                p.lost,
                p.new.tokens,
                p.new.score,
                p.new.errors,
                info["prefix_mismatch"],
                flush=True,
            )
            for q, a, b in zip(dataset.questions, old, new, strict=True):
                writer.writerow(
                    [
                        name,
                        q.id,
                        a.family,
                        a.topic,
                        a.kind,
                        a.correct,
                        b.correct,
                        a.tokens,
                        b.tokens,
                        a.outcome,
                        b.outcome,
                        a.retained,
                        b.retained,
                        a.support,
                        b.support,
                    ]
                )
    combined = pooled(before)
    final = pooled(after)
    clean = {x.key for x in final if x.key not in flags}
    records["combined"] = {
        "paired": group(combined, final),
        "bootstrap95": intervals(combined, final),
        "unflagged": subset(combined, final, clean),
        "error_ceiling": score_ceiling(final),
    }
    public = Dataset.load(root / "../data/Test.csv")
    lhs, rhs = root / "p9public", root / "p10public"
    metrics = [json.loads((x / "metrics.json").read_text()) for x in (lhs, rhs)]
    if public.labels or any(
        m["accuracy"] is not None
        or m["empty_answers"]
        or m["questions_sha256"] != public.checksums["questions"]
        for m in metrics
    ):
        raise ValueError("Invalid public run")
    records["official"] = {"metrics": metrics, "audit": reconcile(public, lhs, rhs, False)}
    records["promote"] = decide(
        [charts[k] for k in ("blind", "reserve", "prev9", "prev8", "holdout")],
        charts["rewrite"],
        metrics[1]["mean_tokens"],
    )
    print("Combined", compare(combined, final), "Promote", records["promote"], flush=True)
    (out / "evaluation.json").write_text(json.dumps(records, default=asdict, indent=2) + "\n")
    labels = [
        "New families 120",
        "Mixed topics 80",
        "Phase 9 blind 200",
        "Phase 8 blind 200",
        "Holdout 200",
        "Close 32",
        "Reworded 32",
        "Boundaries 24",
    ]
    figure(dict(zip(labels, charts.values(), strict=True)), out / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.root, args.out)

import csv
import json
from dataclasses import asdict, replace
from math import isfinite
from pathlib import Path

from telco.audit15 import fit, scale
from telco.audit16 import stability
from telco.controls16 import diagnosis, source_names
from telco.diagnose import Dataset
from telco.phase14 import impact, passage_only
from telco.phase15 import recovery
from telco.reconcile import Snapshot
from telco.reliability import Record, calibrate, records
from telco.runner16 import plans
from telco.validation import Result, compare, describe, read
from telco.verify16 import PHASES, Panel, selected, summarize

HISTORY = tuple(k for k in PHASES if k != "guard")


def decision(lower: list[float], formats: list[int], history: list[int], robust: list[int]) -> str:
    if [len(g) for g in (lower, formats, history, robust)] != [4, 2, 7, 2] or not all(
        isfinite(x) for x in lower
    ):
        raise ValueError("Incomplete gates")
    return "candidate" if min(lower) > 0 and min(formats + history + robust) >= 0 else "retain"


def attribution(
    first: list[Result], second: list[Result], ideal: list[Result], other: list[Result]
) -> dict[str, int]:
    for group in (second, ideal, other):
        compare(first, group)
    missed = [
        (a, b, c, d)
        for a, b, c, d in zip(first, second, ideal, other, strict=True)
        if not a.correct and not b.correct
    ]
    return {
        "wrong_twice": len(missed),
        "both_persistent": sum(not c.correct and not d.correct for _, _, c, d in missed),
        "both_rescued": sum(c.correct and d.correct for _, _, c, d in missed),
    }


def merge(left: Panel, right: Panel) -> Panel:
    if set(left) != set(HISTORY) or set(right) != set(left):
        raise ValueError("Missing version")
    return {
        k: [
            replace(x, key=f"{i}-{x.key}")
            for i, panel in enumerate((left, right))
            for x in panel[k]
        ]
        for k in HISTORY
    }


def load_panel(folder: Path, name: str) -> Panel:
    data = json.loads((folder / (name + ".json")).read_text())
    rows = {k: [Result(**x) for x in group] for k, group in data["rows"].items()}
    if not rows:
        raise ValueError("Missing data")
    if summarize(rows) != data["summary"]:
        raise ValueError("Changed metrics")
    return rows


def historical(root: Path) -> dict[str, object]:
    folder = root / "p16checks"
    banks = {
        name: load_panel(folder, name)
        for name in ("prev9", "old120", "old80", "prev11", "prev12", "prev13", "prev14", "prev15")
    }
    banks["prev10"] = merge(banks.pop("old120"), banks.pop("old80"))
    result = {}
    for k in HISTORY[:-1]:
        bank = banks["prev" + k]
        result[k] = {
            "summary": summarize(bank),
            "vs13": impact(bank["13"], bank["16"]),
            "vs15": impact(bank["15"], bank["16"]),
            "recovery": recovery(bank["13"], bank["15"], bank["16"]),
        }
    return {"panels": result}


def reliability(root: Path, rows: list[Result], data: Dataset) -> dict[str, object]:
    mode = selected(root)
    logs: list[Record] = []
    correct: list[bool] = []
    sizes: list[int] = []
    for run in plans("dev", mode):
        if run.mode != mode:
            continue
        dev = Dataset.load(root / run.bank)
        logs.extend(records(root / run.name))
        correct.extend(r.correct for r in read(dev, root / run.name))
        sizes.extend(len(q.options) or 2 for q in dev.questions)
    alpha = fit(logs, correct, sizes)
    scores = records(root / "p16ref16")
    truth = [r.correct for r in rows]
    calibrated = scale(scores, [len(q.options) or 2 for q in data.questions], alpha)
    return {
        "development_only_scale": alpha,
        "development_n": len(logs),
        "original": calibrate(scores, truth),
        "scaled": calibrate(calibrated, truth),
        "high_confidence_errors": sum(
            s.probability >= 0.9 and not ok for s, ok in zip(scores, truth, strict=True)
        ),
    }


def export(
    root: Path,
    out: Path,
    panel: Panel,
    other: Panel,
    labels: list[str],
    tags: list[str],
    plain: list[Result],
    ideal: list[Result],
) -> None:
    scores = records(root / "p16ref16")
    with (
        (out / "paired.csv").open("w", newline="") as stream,
        (out / "errors.csv").open("w", newline="") as failures,
    ):
        all_rows, errors = csv.writer(stream), csv.writer(failures)
        header = [
            "key",
            "topic",
            "format",
            "route",
            "truth",
            *["phase_" + k for k in PHASES],
            "tokens13",
            "tokens14",
            "tokens15",
            "tokens_guard",
            "tokens16",
            "support_rank",
            "retained",
            "outcome",
            "confidence",
            "neutral",
            "reference",
            "paired_truth",
            "paired13",
            "paired14",
            "paired15",
            "paired_guard",
            "paired16",
        ]
        all_rows.writerow(header)
        errors.writerow(header)
        for i, x in enumerate(panel["16"]):
            line = [
                x.key,
                labels[i],
                x.kind,
                tags[i],
                x.truth,
                *[panel[k][i].answer for k in PHASES],
                panel["13"][i].tokens,
                panel["14"][i].tokens,
                panel["15"][i].tokens,
                panel["guard"][i].tokens,
                x.tokens,
                x.support,
                x.retained,
                x.outcome,
                scores[i].probability,
                plain[i].answer,
                ideal[i].answer,
                other["16"][i].truth,
                *[other[k][i].answer for k in PHASES[-5:]],
            ]
            all_rows.writerow(line)
            if not x.correct:
                errors.writerow(line)


def control(
    root: Path, alt: bool, rows: list[Result]
) -> tuple[list[Result], list[Result], dict[str, object]]:
    bank, reference, prefix = source_names(alt)
    data = Dataset.load(root / bank)
    plain = read(data, root / (prefix + "plain"))
    ideal = read(data, root / (prefix + "oracle"))
    for a, b in zip(
        Snapshot.load(root / reference), Snapshot.load(root / (prefix + "plain")), strict=True
    ):
        if (
            a.key != b.key
            or a.ids != b.ids
            or a.texts != b.texts
            or passage_only(a.prompt) != passage_only(b.prompt)
        ):
            raise ValueError("Fixed control drift")
    return (
        plain,
        ideal,
        {
            "fixed": describe(plain),
            "ideal": describe(ideal),
            "effects": diagnosis(rows, plain, ideal),
        },
    )


def evaluate(root: Path, out: Path) -> dict[str, object]:
    folder = root / "p16checks"
    primary = json.loads((folder / "primary.json").read_text())
    primary.pop("rows")
    paired = json.loads((folder / "paired.json").read_text())
    paired.pop("rows")
    group = load_panel(folder, "primary")
    data = Dataset.load(root / "p16blind")
    other = load_panel(folder, "paired")
    labels = json.loads((root / "p16blind/strata.json").read_text())
    new = group["16"]
    plain, ideal, controls = control(root, False, new)
    _, alternate, alt = control(root, True, other["16"])
    persistent = attribution(new, other["16"], ideal, alternate)
    export(root, out, group, other, labels, primary["case_routes"], plain, ideal)
    pairs = {
        k: {**stability(group[k], rows), "summary": asdict(describe(rows))}
        for k, rows in other.items()
    }
    past = historical(root)
    gap = []
    for k in HISTORY[:-1]:
        summary = (
            load_panel(folder, "prev" + k)
            if k != "10"
            else merge(load_panel(folder, "old120"), load_panel(folder, "old80"))
        )
        gap.append(describe(summary["16"]).correct - describe(summary["13"]).correct)
    delta = [primary["tests"][k]["ci95"]["score"][0] for k in PHASES[-5:-1]]
    formats = [m["16"]["correct"] - m["13"]["correct"] for m in primary["formats"].values()]
    robustness = [
        stability(new, other["16"])["both_correct"]
        - stability(group["13"], other["13"])["both_correct"],
        describe(other["16"]).correct - describe(other["13"]).correct,
    ]
    action = decision(delta, formats, gap, robustness)
    repeat = json.loads((folder / "repeat.json").read_text())
    if repeat["runs"]["16"]["audit"] != primary["runs"]["16"]["audit"]:
        raise ValueError("Repeat mismatch")
    return {
        "primary": primary,
        "history": past,
        "paired": paired,
        "pairs": pairs,
        "controls": controls,
        "alternate": alt,
        "persistence": persistent,
        "calibration": reliability(root, new, data),
        "official": json.loads((folder / "official.json").read_text()),
        "decision": action,
        "history_gaps": gap,
        "repeat": repeat,
        "development": json.loads((root / "p16decision.json").read_text()),
        "quality": json.loads((root / "p16quality.json").read_text()),
    }


if __name__ == "__main__":
    root = Path("../runs")
    out = root / "p16results"
    out.mkdir(exist_ok=True)
    report = evaluate(root, out)
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, default=asdict) + "\n")
    print(report["decision"], report["history_gaps"], report["controls"])

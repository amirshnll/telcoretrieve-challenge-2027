import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from telco.audit15 import fit, pair_stats, scale
from telco.controls15 import drift
from telco.diagnose import Dataset
from telco.phase14 import impact, passage_only
from telco.reconcile import Snapshot
from telco.reliability import Record, calibrate, records
from telco.runner15 import plans
from telco.validation import Result, compare, describe, read
from telco.verify14 import stability
from telco.verify15 import PHASES, Panel, merge_panels, selected, summarize


def decision(lower: list[float], formats: list[int], history: list[int], robust: list[int]) -> str:
    if [len(g) for g in (lower, formats, history, robust)] != [2, 2, 6, 2]:
        raise ValueError("Incomplete gates")
    return "candidate" if min(lower) > 0 and min(formats + history + robust) >= 0 else "retain"


def recovery(
    before: list[Result], current: list[Result], next_rows: list[Result]
) -> dict[str, int]:
    compare(before, current)
    compare(before, next_rows)
    cases = list(zip(before, current, next_rows, strict=True))
    return {
        "lost_before": sum(a.correct and not b.correct for a, b, _ in cases),
        "recovered": sum(a.correct and not b.correct and c.correct for a, b, c in cases),
        "new_losses": sum(a.correct and b.correct and not c.correct for a, b, c in cases),
    }


def load_panel(folder: Path, name: str) -> Panel:
    data = json.loads((folder / (name + ".json")).read_text())
    rows = {k: [Result(**x) for x in group] for k, group in data["rows"].items()}
    if not rows:
        raise ValueError("Missing data")
    if name != "stress" and summarize(rows) != data["summary"]:
        raise ValueError("Changed metrics")
    return rows


def historical(root: Path) -> dict[str, object]:
    folder = root / "p15checks"
    banks = {
        name: load_panel(folder, name)
        for name in ("prev9", "old120", "old80", "prev11", "prev12", "prev13", "prev14")
    }
    banks["prev10"] = merge_panels(banks.pop("old120"), banks.pop("old80"))
    result = {}
    for k in PHASES[:-1]:
        bank = banks["prev" + k]
        result[k] = {
            "summary": summarize(bank),
            "vs13": impact(bank["13"], bank["15"]),
            "vs14": impact(bank["14"], bank["15"]),
            "recovery": recovery(bank["13"], bank["14"], bank["15"]),
        }
    rewritten = Dataset.load(root / "p14rewrite")
    variants = {
        k: read(rewritten, root / ("p14rewrite" + k if k != "15" else "p15rewrite"))
        for k in ("13", "14", "15")
    }
    rewrites = {k: stability(banks["prev14"][k], v) for k, v in variants.items()}
    old = banks["prev14"]
    oracle = read(Dataset.load(root / "p14blind"), root / "p14oracle")
    matched = read(Dataset.load(root / "p14blind"), root / "p14matched")
    keys = [
        i
        for i, r in enumerate(old["14"])
        if r.outcome == "generator"
        and all(
            not rows[i].correct
            for rows in (old["13"], matched, oracle, variants["13"], variants["14"])
        )
    ]
    if len(keys) != 13:
        raise ValueError("Prior error set changed")
    repaired = sum(old["15"][i].correct for i in keys)
    both = sum(old["15"][i].correct and variants["15"][i].correct for i in keys)
    return {
        "panels": result,
        "rewrite": rewrites,
        "previous_persistent": {"total": len(keys), "repaired": repaired, "both_forms": both},
    }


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
    scores = records(root / "p15ref15")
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
    scores = records(root / "p15ref15")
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
        ]
        all_rows.writerow(header)
        errors.writerow(header)
        for i, x in enumerate(panel["15"]):
            line = [
                x.key,
                labels[i],
                x.kind,
                tags[i],
                x.truth,
                *[panel[k][i].answer for k in PHASES],
                panel["13"][i].tokens,
                panel["14"][i].tokens,
                x.tokens,
                x.support,
                x.retained,
                x.outcome,
                scores[i].probability,
                plain[i].answer,
                ideal[i].answer,
                other["15"][i].truth,
                *[other[k][i].answer for k in ("13", "14", "15")],
            ]
            all_rows.writerow(line)
            if not x.correct:
                errors.writerow(line)


def evaluate(root: Path, out: Path) -> dict[str, object]:
    folder = root / "p15checks"
    primary = json.loads((folder / "primary.json").read_text())
    primary.pop("rows")
    group = load_panel(folder, "primary")
    data = Dataset.load(root / "p15blind")
    partner = Dataset.load(root / "p15stress")
    other = load_panel(folder, "stress")
    labels = json.loads((root / "p15blind/strata.json").read_text())
    plain = read(data, root / "p15plain")
    ideal = read(data, root / "p15oracle")
    for a, b in zip(
        Snapshot.load(root / "p15ref15"), Snapshot.load(root / "p15plain"), strict=True
    ):
        if a.ids != b.ids or passage_only(a.prompt) != passage_only(b.prompt):
            raise ValueError("Fixed control drift")
    export(root, out, group, other, labels, primary["case_routes"], plain, ideal)
    measurements = {
        k: pair_stats(group[k], rows, data.questions, partner.questions)
        for k, rows in other.items()
    }
    pairs = {k: {**measurements[k], "summary": asdict(describe(rows))} for k, rows in other.items()}
    new = group["15"]
    controls = {
        "fixed": describe(plain),
        "ideal": describe(ideal),
        "effects": drift(new, plain, ideal),
        "by_topic": Counter(
            labels[i]
            for i, r in enumerate(new)
            if not r.correct and not plain[i].correct and not ideal[i].correct
        ),
    }
    past = historical(root)
    gap = []
    for k in PHASES[:-1]:
        summary = (
            load_panel(folder, "prev" + k)
            if k != "10"
            else merge_panels(load_panel(folder, "old120"), load_panel(folder, "old80"))
        )
        gap.append(
            describe(summary["15"]).correct
            - max(describe(summary[p]).correct for p in ("13", "14"))
        )
    delta = [primary["tests"][k]["ci95"]["score"][0] for k in ("13", "14")]
    formats = [
        m["15"]["correct"] - max(m["13"]["correct"], m["14"]["correct"])
        for m in primary["formats"].values()
    ]
    robustness = [
        measurements["15"]["both_correct"] - measurements[p]["both_correct"] for p in ("13", "14")
    ]
    action = decision(delta, formats, gap, robustness)
    repeat = json.loads((folder / "repeat.json").read_text())
    if repeat["runs"]["15"]["audit"] != primary["runs"]["15"]["audit"]:
        raise ValueError("Repeat mismatch")
    return {
        "primary": primary,
        "history": past,
        "pairs": pairs,
        "controls": controls,
        "calibration": reliability(root, new, data),
        "official": json.loads((folder / "official.json").read_text()),
        "decision": action,
        "history_gaps": gap,
        "repeat": repeat,
        "transfer": json.loads((root / "p15transfer.json").read_text()),
        "development": json.loads((root / "p15decision.json").read_text()),
        "quality": json.loads((root / "p15quality.json").read_text()),
    }


if __name__ == "__main__":
    root = Path("../runs")
    out = root / "p15results"
    out.mkdir(exist_ok=True)
    report = evaluate(root, out)
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, default=asdict) + "\n")
    print(report["decision"], report["history_gaps"], report["controls"])

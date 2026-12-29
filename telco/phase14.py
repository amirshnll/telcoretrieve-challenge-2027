import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from telco.diagnose import Dataset
from telco.fourteen import Policy
from telco.oracle14 import fixed, oracle
from telco.reconcile import Snapshot
from telco.reliability import records
from telco.runner import Builder
from telco.thirteen import Policy as Previous
from telco.validation import Result, compare, describe, intervals, read
from telco.verify14 import (
    PHASES,
    Panel,
    combine,
    compare_six,
    details,
    journal,
    load,
    partition,
    stability,
    summarize,
)


def passage_only(text: str) -> str:
    source, sep, _ = text.partition("Passages:\n")[2].rpartition("\n\nQuestion: ")
    if not sep or not source:
        raise ValueError("Missing context")
    return source


def impact(a: list[Result], b: list[Result]) -> dict[str, int | float]:
    paired = compare(a, b)
    return {
        "fixed": paired.gained,
        "introduced": paired.lost,
        "net": paired.gained - paired.lost,
        "changed": paired.changed,
        "token_savings_pct": 100 * (1 - paired.new.tokens / paired.old.tokens),
        "pp": paired.accuracy_pp,
        "score_delta": paired.new.score - paired.old.score,
        "exact": paired.p_exact,
    }


def restore(base: list[Result], before: list[Result], after: list[Result]) -> dict[str, int]:
    compare(base, before)
    compare(base, after)
    lost = [z for x, y, z in zip(base, before, after, strict=True) if x.correct and not y.correct]
    return {
        "original_losses": len(lost),
        "recovered": sum(x.correct for x in lost),
        "new_losses": sum(
            x.correct and y.correct and not z.correct
            for x, y, z in zip(base, before, after, strict=True)
        ),
    }


def verdict(
    primary_delta: float, lower: float, savings: float, historical_losses: int, stable: bool
) -> str:
    return (
        "candidate"
        if primary_delta >= 0 and lower > 0 and savings > 0 and not historical_losses and stable
        else "retain"
    )


def partition_errors(
    before: list[Result], control: list[Result], after: list[Result], labels: list[str]
) -> dict[str, object]:
    compare(before, control)
    compare(before, after)
    stats: dict[str, Counter[str]] = {}
    errors = fixed_count = persistent = 0
    for a, b, c, label in zip(before, control, after, labels, strict=True):
        if a.outcome != "generator":
            continue
        row = stats.setdefault(label, Counter())
        errors += 1
        row["errors"] += 1
        row["neutral_fixed"] += int(b.correct)
        row["fixed"] += int(c.correct)
        row["persistent"] += int(not b.correct and not c.correct)
        persistent += int(not b.correct and not c.correct)
        fixed_count += int(c.correct)
    return {"errors": errors, "fixed": fixed_count, "persistent": persistent, "by_topic": stats}


def record_cases(
    out: Path,
    panel: Panel,
    other: Panel,
    control: list[Result],
    labels: list[str],
    groups: list[str],
) -> None:
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "case",
                "topic",
                "format",
                "route",
                "truth",
                *["phase_" + k for k in PHASES],
                "control",
                "repeat13",
                "repeat14",
                "tokens13",
                "tokens14",
                "status13",
                "status14",
                "support",
                "retained",
            ]
        )
        for i, row in enumerate(panel["14"]):
            before = panel["13"][i]
            writer.writerow(
                [
                    row.key,
                    labels[i],
                    row.kind,
                    groups[i],
                    row.truth,
                    *[panel[k][i].answer for k in PHASES],
                    control[i].answer,
                    *[other[k][i].answer if other else "" for k in ("13", "14")],
                    before.tokens,
                    row.tokens,
                    before.outcome,
                    row.outcome,
                    row.support,
                    row.retained,
                ]
            )


def history(root: Path, out: Path) -> dict[str, object]:
    folder = root / "p14checks"
    banks = {
        name: load(folder, name)
        for name in ("prev9", "old120", "old80", "prev11", "prev12", "prev13")
    }
    banks["prev10"] = combine(banks.pop("old120"), banks.pop("old80"))
    result: dict[str, object] = {}
    for p in PHASES[:-1]:
        bank = banks["prev" + p]
        result[p] = {
            "summary": summarize(bank),
            "vs13": impact(bank["13"], bank["14"]),
            "vs_native": impact(bank[p], bank["14"]),
            "recovery": restore(bank[p], bank["13"], bank["14"]),
        }
    panel = banks["prev13"]
    source = Dataset.load(root / "p13blind")
    info = details(root, "p14plain", source, fixed)
    for a, b in zip(
        Snapshot.load(root / "p13ref13"), Snapshot.load(root / "p14plain"), strict=True
    ):
        if a.ids != b.ids or passage_only(a.prompt) != passage_only(b.prompt):
            raise ValueError("Changed evidence")
    control = read(source, root / "p14plain")
    labels = json.loads((root / "p13blind/strata.json").read_text())
    routes = json.loads((folder / "prev13.json").read_text())["case_routes"]
    status = partition_errors(panel["13"], control, panel["14"], labels)
    if status["errors"] != 26:
        raise ValueError("Historical count")
    record_cases(out / "historical.csv", panel, {}, control, labels, routes)
    with (
        (out / "historical.csv").open() as stream,
        (out / "errors.csv").open("w", newline="") as dest,
    ):
        reader = csv.reader(stream)
        writer = csv.writer(dest)
        header = next(reader)
        writer.writerow(header)
        writer.writerows(row for row in reader if row[header.index("status13")] == "generator")
    return {
        "panels": result,
        "original_errors": status,
        "fixed_context": info,
        "neutral": describe(control),
        "topics": partition(panel, labels),
    }


def evaluate(root: Path, out: Path) -> dict[str, object]:
    folder = root / "p14checks"
    info = json.loads((folder / "primary.json").read_text())
    info.pop("raw")
    groups = load(folder, "primary")
    data = Dataset.load(root / "p14blind")
    rewrites = Dataset.load(root / "p14rewrite")
    decision = json.loads((root / "p14decision.json").read_text())
    mode = decision["choice"]
    p = Policy(mode)
    extra: dict[str, object] = {}
    repeat: Panel = {}
    jobs: list[tuple[str, Dataset, Builder]] = [
        ("p14matched", data, p),
        ("p14oracle", data, oracle),
        ("p14rewrite13", rewrites, Previous("focus")),
        ("p14rewrite14", rewrites, p),
    ]
    for name, d, builder in jobs:
        extra[name] = details(root, name, d, builder)
        if isinstance(builder, Policy):
            journal(root / name, d, mode)
    for k in ("13", "14"):
        repeat[k] = read(rewrites, root / ("p14rewrite" + k))
    labels = json.loads((root / "p14blind/strata.json").read_text())
    ideal = read(data, root / "p14oracle")
    matched = read(data, root / "p14matched")
    record_cases(out / "paired.csv", groups, repeat, ideal, labels, info["case_routes"])
    for a, b in zip(
        Snapshot.load(root / "p14ref13"), Snapshot.load(root / "p14matched"), strict=True
    ):
        if a.ids != b.ids or a.texts != b.texts:
            raise ValueError("Mismatched control")
    base, new = groups["13"], groups["14"]
    tests = compare_six(groups)
    controls = {
        "runs": extra,
        "matched": describe(matched),
        "oracle": describe(ideal),
        "prompt_only": impact(base, matched),
        "expansion": impact(matched, new),
        "source_only": impact(new, ideal),
    }
    persistent = [
        i
        for i, x in enumerate(new)
        if x.outcome == "generator"
        and all(not rows[i].correct for rows in [base, matched, ideal, repeat["14"], repeat["13"]])
    ]
    confidence = records(root / "p14ref14")
    tuning = {
        "wrong_all_controls_and_rewrites": len(persistent),
        "families": len({new[i].family for i in persistent}),
        "by_topic": Counter(labels[i] for i in persistent),
        "high_confidence_errors": sum(
            not r.correct and c.probability >= 0.9 for r, c in zip(new, confidence, strict=True)
        ),
        "generator_against_oracle_and_rewrite": partition_errors(new, ideal, repeat["14"], labels),
        "trained": False,
    }
    stress = {k: stability(groups[k], repeat[k]) for k in repeat}
    h = history(root, out)
    history_loss = sum(
        compare(load(folder, name)["13"], load(folder, name)["14"]).accuracy_pp < 0
        for name in ("prev9", "prev11", "prev12", "prev13")
    )
    history_loss += int(
        compare(
            combine(load(folder, "old120"), load(folder, "old80"))["13"],
            combine(load(folder, "old120"), load(folder, "old80"))["14"],
        ).accuracy_pp
        < 0
    )
    vs = compare(base, new)
    action = verdict(
        vs.accuracy_pp,
        intervals(base, new)["score"][0],
        1 - vs.new.tokens / vs.old.tokens,
        history_loss,
        compare(base, repeat["13"]).changed >= compare(new, repeat["14"]).changed,
    )
    official = json.loads((folder / "official.json").read_text())
    return {
        "primary": info,
        "tests": tests,
        "effect": impact(base, new),
        "history": h,
        "stability": stress,
        "controls": controls,
        "tuning": tuning,
        "official": official,
        "development": decision,
        "historical_guard": json.loads((root / "p14guard.json").read_text()),
        "quality": json.loads((root / "p14quality.json").read_text()),
        "recommendation": action,
        "history_regressions": history_loss,
    }


if __name__ == "__main__":
    root = Path("../runs")
    out = root / "p14results"
    out.mkdir(exist_ok=True)
    report = evaluate(root, out)
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, default=asdict) + "\n")
    print(report["effect"], report["tuning"], report["recommendation"])

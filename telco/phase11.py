import argparse
import csv
import json
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

from telco.contrast11 import (
    CASES,
    PHASES,
    Triple,
    compare_three,
    read_group,
    report_slice,
    summarize,
    verify_runs,
)
from telco.trial11 import accepted, persistence
from telco.validation import Paired


def holm(a: float, b: float) -> tuple[float, float]:
    if not (0 <= a <= 1 and 0 <= b <= 1):
        raise ValueError("Invalid probability")
    first = min(1.0, 2 * min(a, b))
    second = max(first, a, b)
    return (first, second) if a <= b else (second, first)


def join(left: Triple, right: Triple) -> Triple:
    merged = []
    for a, b in zip(left, right, strict=True):
        merged.append(
            [
                replace(x, key=f"{prefix}-{x.key}")
                for prefix, rows in (("blind", a), ("reserve", b))
                for x in rows
            ]
        )
    u, v, w = merged
    return u, v, w


def guard(data: Triple) -> float:
    return compare_three(data)["9"].accuracy_pp


def grouped(data: Triple, groups: list[str]) -> dict[str, dict[str, Paired]]:
    keys: dict[str, set[str]] = defaultdict(set)
    for x, label in zip(data[0], groups, strict=True):
        keys[label].add(x.key)
    return {k: report_slice(data, ids) for k, ids in sorted(keys.items())}


def details(data: Triple, bank: Path) -> dict[str, object]:
    styles = json.loads((bank / "strata.json").read_text())
    words = [
        json.loads(line)["value"] for line in (bank / "provenance.jsonl").read_text().splitlines()
    ]
    stats = compare_three(data)
    return {
        "strata": grouped(data, styles),
        "operators": grouped(data, words),
        "holm_vs_9_10": holm(stats["9"].p_exact, stats["10"].p_exact),
        "persistent_supported": persistence(list(data)),
    }


def save_changes(out: Path, groups: dict[str, Triple]) -> None:
    with out.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["panel", "key", "family", "format", "truth"]
            + [
                f"{s}_{p}"
                for p in PHASES
                for s in ("answer", "tokens", "stage", "support", "retained")
            ]
        )
        for name, triple in groups.items():
            for rows in zip(*triple, strict=True):
                x = rows[0]
                writer.writerow(
                    [
                        name,
                        x.key,
                        x.family,
                        x.kind,
                        x.truth,
                        *[
                            v
                            for r in rows
                            for v in (r.answer, r.tokens, r.outcome, r.support, r.retained)
                        ],
                    ]
                )


def stage(root: Path, out: Path, name: str, mode: str) -> None:
    record = verify_runs(root, name, mode)
    panel: dict[str, object] = {"runs": record}
    if name != "official":
        data = read_group(root, name)
        panel.update(summarize(data))
        if name == "primary":
            panel.update(details(data, root / "p11set/blind"))
        if name in {"multi", "probes"}:
            panel["topics"] = grouped(
                data,
                [
                    "table"
                    if x.topic == "field"
                    else ("clause" if name == "multi" else "exceptions")
                    for x in data[0]
                ],
            )
        p = compare_three(data)
        print(
            name,
            p["9"].old.correct,
            p["10"].old.correct,
            p["9"].new.correct,
            p["9"].new.score,
            flush=True,
        )
    with (out / (name + ".json")).open("x") as stream:
        print(json.dumps(panel, default=asdict, indent=2), file=stream)


def aggregate(root: Path, out: Path) -> None:
    panels = {k: json.loads((out / (k + ".json")).read_text()) for k in CASES}
    data = {name: read_group(root, name) for name in CASES if name != "official"}
    previous = join(data["old120"], data["old80"])
    panels["prev10"] = summarize(previous)
    save_changes(out / "changes.csv", data)
    p = compare_three(data["primary"])
    main = p["9"].new
    guards = [guard(t) for t in (previous, data["prev9"], data["rewrite"])]
    valid = all(
        record["metrics"]["empty_answers"] == 0
        for k in CASES
        for record in panels[k]["runs"].values()
    )
    decision = accepted(
        [(x.old.accuracy, x.old.score) for x in p.values()],
        (main.accuracy, main.score),
        guards,
        valid,
    )
    development = json.loads((root / "p11decision.json").read_text())
    persistent = development["persistent"]
    panel = panels["primary"]["persistent_supported"]
    ready = all(
        d["families"] >= 10 and d["ceiling"]["interval95"][0] > 5 for d in (persistent, panel)
    )
    panels.update(
        {
            "development": development,
            "quality": json.loads((root / "p11quality.json").read_text()),
            "guards_pp": guards,
            "promote": decision,
            "training_evidence": ready,
        }
    )
    with (out / "evaluation.json").open("x") as stream:
        print(json.dumps(panels, default=asdict, indent=2), file=stream)
    print("Promote", decision, "guards", guards, "training evidence", ready)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=(*CASES, "aggregate"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    if args.stage == "aggregate":
        aggregate(args.root, args.out)
    else:
        mode = json.loads((args.root / "p11decision.json").read_text())["mode"]
        stage(args.root, args.out, args.stage, mode)

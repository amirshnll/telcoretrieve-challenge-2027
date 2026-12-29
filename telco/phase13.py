import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from telco.contrast13 import PHASES, Panel, combine, compare_five, load, subset, summarize
from telco.selection13 import Score, gate
from telco.tradeoff12 import Point, frontier
from telco.validation import compare
from telco.verification13 import HISTORY


def decision(panel: Panel, controls: list[Panel]) -> dict[str, object]:
    previous = [Score.of(panel[k]) for k in PHASES[:-1]]
    deltas = [compare(group["9"], group["13"]).accuracy_pp for group in controls]
    new = Score.of(panel["13"])
    return {
        "pass": gate(new, previous, deltas),
        "historical_delta_vs9": deltas,
        "primary_correct_vs_best": new.correct - max(s.correct for s in previous),
        "primary_score_vs_best": new.score - max(s.score for s in previous),
        "fn_vs_eleven": new.fn - previous[2].fn,
    }


def dual_counts(panel: Panel, mask: list[bool]) -> dict[str, dict[str, int]]:
    dual = subset(panel, mask)
    return {
        p: {
            "n": len(rows),
            "retrieved": sum(bool(x.support) for x in rows),
            "retained": sum(x.retained for x in rows),
            "correct": sum(x.correct for x in rows),
        }
        for p, rows in dual.items()
    }


def write_rows(
    path: Path,
    panels: dict[str, Panel],
    extras: dict[str, tuple[list[str], list[float], list[float]]],
) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "panel",
                "key",
                "family",
                "format",
                "truth",
                "route",
                "raw_probability",
                "scaled_probability",
            ]
            + [
                f"{s}_{k}"
                for k in PHASES
                for s in ("answer", "tokens", "stage", "support", "retained")
            ]
        )
        for name, panel in panels.items():
            routes, probs, scaled = extras[name]
            for group, route, prob, score in zip(
                zip(*(panel[k] for k in PHASES), strict=True), routes, probs, scaled, strict=True
            ):
                x = group[0]
                writer.writerow(
                    [
                        name,
                        x.key,
                        x.family,
                        x.kind,
                        x.truth,
                        route,
                        prob,
                        score,
                        *[
                            v
                            for r in group
                            for v in (r.answer, r.tokens, r.outcome, r.support, r.retained)
                        ],
                    ]
                )


def aggregate(root: Path, out: Path) -> None:
    folder = root / "p13checks"
    groups = {}
    panels = {}
    extras = {}
    for name in ("primary", *HISTORY):
        data = json.loads((folder / (name + ".json")).read_text())
        groups[name] = load(folder, name)
        data.pop("raw")
        extras[name] = (data.pop("case_routes"), data.pop("probabilities"), data.pop("scaled"))
        panels[name] = data
    main = groups["primary"]
    old = combine(groups["old120"], groups["old80"])
    panels["prev10"] = {"summary": summarize(old)}
    panels["official"] = json.loads((folder / "official.json").read_text())
    kinds = json.loads((root / "p13blind/strata.json").read_text())
    quality = json.loads((root / "p13quality.json").read_text())
    if quality["flagged"] or len(kinds) != 320:
        raise ValueError("Unverified data")
    history = [groups["prev9"], old, groups["prev11"], groups["prev12"]]
    report = {
        "panels": panels,
        "gate": decision(main, history),
        "primary_tests": compare_five(main),
        "pareto": frontier({k: Point.from_rows(v) for k, v in main.items()}),
        "quality": quality,
        "dual": dual_counts(main, [k in {"tables", "clauses"} for k in kinds]),
        "cohort": json.loads((root / "p13blind/manifest.json").read_text()),
        **{
            k: json.loads((root / ("p13" + k + ".json")).read_text())
            for k in ("attribution", "headers", "decision")
        },
    }
    print(report["gate"], report["pareto"])
    out.mkdir(exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, default=asdict) + "\n")
    write_rows(out / "paired.csv", groups, extras)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    aggregate(args.root, args.out)

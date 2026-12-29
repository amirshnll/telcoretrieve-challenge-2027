import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from telco.contrast12 import PHASES, Panel, holm, merge, stats
from telco.tradeoff12 import Point, approve, frontier
from telco.validation import Result, compare, intervals


def subset(panel: Panel, mask: list[bool]) -> Panel:
    return {p: [x for x, m in zip(rows, mask, strict=True) if m] for p, rows in panel.items()}


def compare_all(panel: Panel) -> dict[str, dict[str, object]]:
    pairs = [compare(panel[k], panel["12"]) for k in PHASES[:-1]]
    adjusted = holm([c.p_exact for c in pairs])
    return {
        p: {
            "gained": x.gained,
            "lost": x.lost,
            "changed": x.changed,
            "pp": x.accuracy_pp,
            "score_delta": x.new.score - x.old.score,
            "tokens_delta": x.new.tokens - x.old.tokens,
            "exact": x.p_exact,
            "holm": a,
            "ci95": intervals(panel[p], panel["12"]),
        }
        for p, x, a in zip(PHASES[:-1], pairs, adjusted, strict=True)
    }


def evaluate_gate(panel: Panel, general: Panel, history: list[Panel]) -> dict[str, object]:
    scores = [Point.from_rows(panel[k]) for k in PHASES]
    deltas = [compare(rows["9"], rows["12"]).accuracy_pp for rows in history]
    current, old = (Point.from_rows(general[k]) for k in ("12", "9"))
    return {
        "passed": approve(scores[-1], scores[:3], current, old, deltas),
        "history_pp_vs9": deltas,
        "general_accuracy_count_delta": current.correct - old.correct,
        "general_fp_delta": current.fp - old.fp,
        "primary_correct_vs_best": scores[-1].correct - max(x.correct for x in scores[:-1]),
        "primary_score_vs_best": scores[-1].score - max(x.score for x in scores[:-1]),
    }


def csv_rows(
    path: Path, panels: dict[str, Panel], extras: dict[str, tuple[list[str], list[float]]]
) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["panel", "key", "family", "format", "truth", "route", "probability"]
            + [
                f"{s}_{k}"
                for k in PHASES
                for s in ("answer", "tokens", "stage", "support", "retained")
            ]
        )
        for name, panel in panels.items():
            routes, probs = extras[name]
            for group, route, prob in zip(
                zip(*(panel[k] for k in PHASES), strict=True), routes, probs, strict=True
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
                        *[
                            v
                            for r in group
                            for v in (r.answer, r.tokens, r.outcome, r.support, r.retained)
                        ],
                    ]
                )


def load_panel(folder: Path, name: str) -> Panel:
    raw = json.loads((folder / (name + ".json")).read_text())["raw"]
    return {k: [Result(**x) for x in raw[k]] for k in PHASES}


def aggregate(root: Path, out: Path) -> None:
    panels = {}
    reports = {}
    extras = {}
    folder = root / "p12checks"
    for name in ("primary", "prev9", "old120", "old80", "prev11", "rewrite", "multi", "probes"):
        block = json.loads((folder / (name + ".json")).read_text())
        panel = load_panel(folder, name)
        if stats(panel) != block["summary"]:
            raise ValueError("Invalid summary")
        panels[name] = panel
        block.pop("raw")
        extras[name] = (block.pop("case_routes"), block.pop("probabilities"))
        reports[name] = block
    main = panels["primary"]
    combined = merge(panels["old120"], panels["old80"])
    kinds = json.loads((root / "p12blind/strata.json").read_text())
    general = subset(main, [k in {"field", "quantity", "actor", "definition"} for k in kinds])
    double = subset(main, [k == "double" for k in kinds])
    if len(general["9"]) != 200 or len(double["9"]) != 40:
        raise ValueError("Wrong validation strata")
    reports["official"] = json.loads((folder / "official.json").read_text())
    reports["prev10"] = {"summary": stats(combined)}
    history = [panels["prev9"], combined, panels["prev11"], panels["rewrite"]]
    report = {
        "panels": reports,
        "gate": evaluate_gate(main, general, history),
        "primary_tests": compare_all(main),
        "double_exploratory": compare_all(double),
        "pareto": frontier({k: Point.from_rows(v) for k, v in main.items()}),
        "quality": json.loads((root / "p12quality.json").read_text()),
        "development": json.loads((root / "p12decision.json").read_text()),
    }
    print(report["gate"], report["pareto"])
    out.mkdir(exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, default=asdict) + "\n")
    csv_rows(out / "changes.csv", panels, extras)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    aggregate(args.root, args.out)

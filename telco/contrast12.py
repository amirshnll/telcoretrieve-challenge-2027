import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from open_telco_rag.types import SearchResult

from telco.adaptive12 import Router
from telco.audit import audit
from telco.audit11 import paired_body, sources
from telco.audit12 import quality, verify_order
from telco.balanced import prompt
from telco.complement12 import Specialist
from telco.contrast11 import CASES, read_group, verify_runs
from telco.diagnose import Dataset
from telco.eleven import policy
from telco.reconcile import Snapshot, verify_prompt
from telco.reliability import records
from telco.runner import Builder
from telco.tenth import select
from telco.trial11 import errors
from telco.validation import Result, compare, describe, read

PHASES = ("9", "10", "11", "12")
PANELS = {k: (*v, "p12" + k) for k, v in CASES.items()}
PANELS["prev11"] = (*CASES["primary"], "p12prev11")
PANELS["primary"] = ("p12blind", "p12ref9", "p12ref10", "p12ref11", "p12ref12")
PANELS["official"] = (*CASES["official"], "p12public")
Panel = dict[str, list[Result]]


def holm(values: list[float]) -> list[float]:
    if len(values) != 3 or not all(0 <= v <= 1 for v in values):
        raise ValueError("Invalid tests")
    out = [0.0] * 3
    peak = 0.0
    for i, k in enumerate(sorted(range(3), key=lambda j: values[j])):
        peak = min(1.0, max(peak, (3 - i) * values[k]))
        out[k] = peak
    return out


def stats(panel: Panel) -> dict[str, dict[str, object]]:
    result = {}
    for phase in PHASES:
        rows = panel[phase]
        compare(panel["9"], rows)
        result[phase] = {
            **asdict(describe(rows)),
            **errors(rows),
            "mean_tokens": mean(x.tokens for x in rows),
        }
    return result


def groups(panel: Panel, labels: list[str]) -> dict[str, dict[str, dict[str, object]]]:
    return {
        k: stats(
            {
                p: [r for r, l in zip(rows, labels, strict=True) if l == k]
                for p, rows in panel.items()
            }
        )
        for k in sorted(set(labels))
    }


def merge(left: Panel, right: Panel) -> Panel:
    return {
        p: [
            replace(x, key=f"{i}-{x.key}")
            for i, group in enumerate((left, right))
            for x in group[p]
        ]
        for p in PHASES
    }


def assert_prefix(a: Snapshot, b: Snapshot) -> None:
    n = len(a.ids)
    if a.key != b.key or b.ids[:n] != a.ids or b.texts[:n] != a.texts:
        raise ValueError("Replay drift")


def peaks(folder: Path) -> dict[str, float]:
    samples = [json.loads(line) for line in (folder / "hardware.jsonl").read_text().splitlines()]
    return {k: max(float(x[k]) for x in samples) for k in samples[0] if k != "seconds"}


def check(root: Path, name: str) -> dict[str, object]:
    bank, *runs = PANELS[name]
    data = Dataset.load(root / bank)
    original = Snapshot.load(root / runs[0])
    decision = json.loads((root / "p12decision.json").read_text())
    mode = decision["choice"]
    enhanced = decision["enhanced"]
    if name == "multi":
        runs[-1] = "p12aligned" if enhanced else "p12multi"
        mode = "guard"
    router = (Specialist if enhanced else Router)(mode)
    builders: list[Builder] = [prompt, select(42), policy("neg"), router]
    history = "primary" if name == "prev11" else name
    previous = verify_runs(root, history, "neg") if name != "primary" else {}
    verification: dict[str, object] = {}
    journal = [
        json.loads(line) for line in (root / runs[-1] / "routes.jsonl").read_text().splitlines()
    ]
    labels = [r["route"] for r in journal]
    measured = records(root / runs[-1])
    ids = [q.id for q in data.questions]
    if ids != [r["id"] for r in journal] or len(measured) != len(ids):
        raise ValueError("Invalid row order")
    pairs = sources(root / bank) if name == "multi" else []
    for phase, run, builder in zip(PHASES, runs, builders, strict=True):
        folder = root / run
        meta = json.loads((folder / "metrics.json").read_text())
        if (
            meta["questions_sha256"] != data.checksums["questions"]
            or meta["empty_answers"]
            or meta["count"] != len(ids)
        ):
            raise ValueError("Run mismatch")
        if phase in previous:
            verification[phase] = previous[phase]
            continue
        if phase == "12" and meta["mode"] != mode:
            raise ValueError("Policy drift")
        peak = both = retained = diff = changed = prefix = 0
        for i, (q, a, b) in enumerate(
            zip(data.questions, original, Snapshot.load(folder), strict=True)
        ):
            if phase == "12" and name not in {"primary", "official"}:
                assert_prefix(a, b)
            peak = max(peak, verify_prompt(q, b, builder))
            if phase == "12":
                hits = [SearchResult(t, 0, {}, d) for t, d in zip(b.texts, b.ids, strict=True)]
                if router.choose(q, hits, 4096)[0] != labels[i]:
                    raise ValueError("Route drift")
            diff += int(a.prompt != b.prompt)
            changed += int(a.answer != b.answer)
            prefix += int(a.ids[:5] != b.ids[:5])
            if pairs:
                x, y = pairs[i]
                both += int(paired_body(x, y, "\n".join(b.texts)))
                body = b.prompt.partition("Passages:\n")[2].rpartition(
                    "\n\nQuestion: " + q.question
                )[0]
                retained += int(paired_body(x, y, body))
        verification[phase] = {
            "metrics": meta,
            "audit": audit(data.source, folder),
            "peak_context": peak,
            "prefix_mismatch": prefix,
            "answer_changes_vs9": changed,
            "prompt_changes_vs9": diff,
            "both_retrieved": both if pairs else None,
            "both_retained": retained if pairs else None,
            "peaks": peaks(folder),
        }
    results: dict[str, object] = {
        "runs": verification,
        "routes": Counter(labels),
        "mean_probability": mean(r.probability for r in measured),
    }
    if name == "official":
        if data.labels:
            raise ValueError("Unexpected answers")
        return results
    if name == "primary":
        rows = [read(data, root / run) for run in runs]
    else:
        rows = [*read_group(root, history), read(data, root / runs[-1])]
    panel = dict(zip(PHASES, rows, strict=True))
    verify_order(ids, [r["id"] for r in journal], measured, panel["12"])
    results.update(
        raw=panel,
        summary=stats(panel),
        formats=groups(panel, [x.kind for x in panel["9"]]),
        by_route=groups(panel, labels),
        confidence=quality(measured, panel["12"]),
        case_routes=labels,
        probabilities=[r.probability for r in measured],
    )
    if name in {"primary", "prev11"}:
        kinds = json.loads((root / bank / "strata.json").read_text())
        results["strata"] = groups(panel, kinds)
        if name == "primary":
            results["domains"] = groups(
                panel,
                [
                    "modal" if k in {"double", "choice", "single", "force"} else "general"
                    for k in kinds
                ],
            )
    elif name in {"multi", "probes"}:
        results["strata"] = groups(panel, [x.topic for x in panel["9"]])
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("names", nargs="+", choices=PANELS)
    args = p.parse_args()
    folder = args.root / "p12checks"
    folder.mkdir(exist_ok=True)
    for name in args.names:
        checked = check(args.root, name)
        (folder / (name + ".json")).write_text(json.dumps(checked, default=asdict, indent=2) + "\n")
        print(name, checked["routes"], flush=True)

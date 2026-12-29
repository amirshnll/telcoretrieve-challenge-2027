import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.balanced import prompt
from telco.complement12 import Specialist
from telco.contrast12 import assert_prefix, peaks
from telco.contrast13 import load as archived
from telco.diagnose import Dataset
from telco.eleven import policy
from telco.fourteen import Policy, signal
from telco.integrity13 import decode, evidence_status
from telco.language14 import parse
from telco.reconcile import Snapshot, classify, verify_prompt
from telco.reliability import calibrate, records
from telco.runner import Builder
from telco.tenth import select
from telco.thirteen import Policy as Old
from telco.trial11 import errors
from telco.validation import Result, compare, describe, intervals, read
from telco.verification13 import names, schema

PHASES = ("9", "10", "11", "12", "13", "14")
Panel = dict[str, list[Result]]
Summary = dict[str, dict[str, object]]


def summarize(group: Panel) -> Summary:
    if set(group) != set(PHASES):
        raise ValueError("Incomplete panel")
    result = {}
    for p in PHASES:
        rows = group[p]
        compare(group["9"], rows)
        stats = describe(rows)
        result[p] = {**asdict(stats), **errors(rows), "mean_tokens": mean(x.tokens for x in rows)}
    return result


def subset(group: Panel, mask: list[bool]) -> Panel:
    return {p: [x for x, m in zip(group[p], mask, strict=True) if m] for p in PHASES}


def partition(group: Panel, values: list[str]) -> dict[str, Summary]:
    return {k: summarize(subset(group, [v == k for v in values])) for k in sorted(set(values))}


def combine(left: Panel, right: Panel) -> Panel:
    return {
        p: [
            replace(x, key=f"{i}-{x.key}")
            for i, group in enumerate((left, right))
            for x in group[p]
        ]
        for p in PHASES
    }


def adjust(values: list[float]) -> list[float]:
    if len(values) != 5 or not all(0 <= v <= 1 for v in values):
        raise ValueError("Invalid comparisons")
    scores = [0.0] * 5
    peak = 0.0
    for i, k in enumerate(sorted(range(5), key=lambda j: values[j])):
        peak = min(1.0, max(peak, (5 - i) * values[k]))
        scores[k] = peak
    return scores


def compare_six(group: Panel) -> Summary:
    summarize(group)
    pairs = [compare(group[p], group["14"]) for p in PHASES[:-1]]
    corrected = adjust([x.p_exact for x in pairs])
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
            "ci95": intervals(group[p], group["14"]),
        }
        for p, x, a in zip(PHASES[:-1], pairs, corrected, strict=True)
    }


HISTORY = ("prev9", "old120", "old80", "prev11", "prev12", "prev13")


def panel_names(name: str) -> tuple[str, ...]:
    if name == "primary":
        return ("p14blind", *("p14ref" + p for p in PHASES))
    if name == "official":
        return (*names(name), "p14public")
    if name not in HISTORY:
        raise ValueError(name)
    return (*names("primary" if name == "prev13" else name), "p14" + name)


def validate_log(
    expected: list[str], ids: list[str], visible: list[int], actual: list[int]
) -> None:
    if (
        not expected
        or len(set(expected)) != len(expected)
        or ids != expected
        or len(ids) != len(visible)
        or visible != actual
    ):
        raise ValueError("Invalid routing log")


def stability(rows: list[Result], other: list[Result]) -> dict[str, object]:
    paired = compare(rows, other)
    return {
        "changed": paired.changed,
        "gained": paired.gained,
        "lost": paired.lost,
        "accuracy_pp": paired.accuracy_pp,
        "exact": paired.p_exact,
        "ci95": intervals(rows, other),
        "both_correct": paired.old.correct - paired.lost,
        "agreement": 100 * (1 - paired.changed / len(rows)),
        "rewritten": asdict(paired.new),
    }


def details(root: Path, run: str, data: Dataset, builder: Builder) -> dict[str, object]:
    folder = root / run
    stats = json.loads((folder / "metrics.json").read_text())
    record = audit(data.source, folder)
    schema(
        len(data.questions),
        int(record["calls"]),
        stats["empty_answers"],
        stats["questions_sha256"],
        data.checksums["questions"],
    )
    snaps = Snapshot.load(folder)
    source = stats.get("source_run")
    if source:
        for a, b in zip(Snapshot.load(root / source), snaps, strict=True):
            assert_prefix(a, b)
    peak = max(verify_prompt(q, s, builder) for q, s in zip(data.questions, snaps, strict=True))
    if (folder / "confidence.jsonl").exists() and len(records(folder)) != len(snaps):
        raise ValueError("Missing confidences")
    return {"audit": record, "metrics": stats, "peaks": peaks(folder), "peak_context": peak}


def journal(path: Path, data: Dataset, mode: str) -> list[str]:
    snaps = Snapshot.load(path)
    entries = [json.loads(line) for line in (path / "routes.jsonl").read_text().splitlines()]
    validate_log(
        [q.id for q in data.questions],
        [e["id"] for e in entries],
        [e["visible"] for e in entries],
        [len(s.ids) for s in snaps],
    )
    for q, s, e in zip(data.questions, snaps, entries, strict=True):
        hits = [SearchResult(t, 0, {}, d) for t, d in zip(s.texts, s.ids, strict=True)]
        if Policy(mode).choose(q, hits, 4096)[0] != e["route"]:
            raise ValueError("Route drift")
    return [str(e["route"]) for e in entries]


def check(root: Path, name: str) -> dict[str, object]:
    bank, *runs = panel_names(name)
    data = Dataset.load(root / bank)
    mode = json.loads((root / "p14decision.json").read_text())["choice"]
    tags = journal(root / runs[-1], data, mode)
    builders: list[Builder] = [
        prompt,
        select(42),
        policy("neg"),
        Specialist("lean"),
        Old("focus"),
        Policy(mode),
    ]
    previous = "primary" if name == "prev13" else name
    old = root / "p13checks"
    cached = json.loads((old / (previous + ".json")).read_text()) if name in HISTORY else {}
    panel = archived(old, previous) if name in HISTORY else {}
    checked: dict[str, object] = {}
    for phase, run, builder in zip(PHASES, runs, builders, strict=True):
        folder = root / run
        if phase != "14" and name in HISTORY:
            if audit(data.source, folder) != cached["runs"][phase]["audit"]:
                raise ValueError("Historical output changed")
            checked[phase] = cached["runs"][phase]
            continue
        checked[phase] = details(root, run, data, builder)
        if name == "official":
            if (
                data.labels
                or json.loads((folder / "metrics.json").read_text())["accuracy"] is not None
            ):
                raise ValueError("Unexpected labels")
            continue
        rows = read(data, folder)
        if name == "prev13":
            pairs = json.loads((root / bank / "pairs.json").read_text())
            rows = [
                evidence_status(x, s, [v.fact for v in decode(refs)], q.question)
                for x, s, refs, q in zip(
                    rows, Snapshot.load(folder), pairs, data.questions, strict=True
                )
            ]
        panel[phase] = rows
    first, last = Snapshot.load(root / runs[-2]), Snapshot.load(root / runs[-1])
    changes = Counter(classify(a, b) for a, b in zip(first, last, strict=True))
    signals = [signal(parse(q.question).stem, q.options) for q in data.questions]
    before = [
        json.loads(line)["route"]
        for line in (root / runs[-2] / "routes.jsonl").read_text().splitlines()
    ]
    result: dict[str, object] = {
        "runs": checked,
        "routes": Counter(tags),
        "prior_routes": Counter(before),
        "signals": Counter(signals),
        "drift": changes,
        "changed_answers": sum(a.answer != b.answer for a, b in zip(first, last, strict=True)),
        "added_support": sum(
            bool(set(b.ids) - set(a.ids)) for a, b in zip(first, last, strict=True)
        ),
    }
    if name == "official":
        result["intent_routes"] = {
            kind: Counter(t for k, t in zip(signals, tags, strict=True) if k == kind)
            for kind in sorted(set(signals))
        }
        return result
    current = panel["14"]
    result.update(
        raw=panel,
        summary=summarize(panel),
        formats=partition(panel, [x.kind for x in current]),
        route_scores=partition(panel, tags),
        case_routes=tags,
        confidence=calibrate(records(root / runs[-1]), [r.correct for r in current]),
    )
    if name in {"primary", "prev13"}:
        kinds = json.loads((root / bank / "strata.json").read_text())
        result["strata"] = partition(panel, kinds)
    if name == "primary":
        result["options"] = partition(panel, [str(len(q.options)) for q in data.questions])
    return result


def load(folder: Path, name: str) -> Panel:
    data = json.loads((folder / (name + ".json")).read_text())
    panel = {p: [Result(**x) for x in data["raw"][p]] for p in PHASES}
    if summarize(panel) != data["summary"]:
        raise ValueError("Invalid panel file")
    return panel


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+", choices=[*HISTORY, "primary", "official"])
    root = Path("../runs")
    folder = root / "p14checks"
    folder.mkdir(exist_ok=True)
    for name in p.parse_args().names:
        result = check(root, name)
        (folder / (name + ".json")).write_text(json.dumps(result, default=asdict, indent=2) + "\n")
        print(name, result["routes"], flush=True)

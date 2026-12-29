import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.balanced import prompt
from telco.candidates import Reference
from telco.complement12 import Specialist
from telco.contrast12 import peaks
from telco.diagnose import Dataset
from telco.eleven import keep, policy
from telco.fifteen import Policy as Frozen
from telco.fourteen import Policy as Natural
from telco.integrity13 import decode, evidence_status
from telco.phase15 import load_panel
from telco.reconcile import Snapshot, classify, verify_prompt
from telco.reliability import records
from telco.runner import Builder
from telco.runner15 import Run
from telco.runner16 import plans
from telco.sixteen import Policy
from telco.tenth import select
from telco.thirteen import Policy as Legacy
from telco.trial11 import errors
from telco.validation import Result, compare, describe, intervals, read
from telco.verification13 import schema
from telco.verify14 import details, panel_names, validate_log
from telco.verify15 import check_replay

PHASES = ("9", "10", "11", "12", "13", "14", "15", "guard", "16")
Panel = dict[str, list[Result]]
Summary = dict[str, dict[str, object]]


def summarize(group: Panel) -> Summary:
    if set(group) not in (set(PHASES), set(PHASES) - {"guard"}, set(PHASES[-5:])):
        raise ValueError("Incomplete panel")
    result = {}
    for p in group:
        rows = group[p]
        compare(group["16"], rows)
        stats = describe(rows)
        result[p] = {**asdict(stats), **errors(rows), "mean_tokens": mean(x.tokens for x in rows)}
    return result


def subset(group: Panel, mask: list[bool]) -> Panel:
    return {p: [x for x, m in zip(group[p], mask, strict=True) if m] for p in group}


def partition(group: Panel, values: list[str]) -> dict[str, Summary]:
    return {k: summarize(subset(group, [v == k for v in values])) for k in sorted(set(values))}


def adjust(values: list[float]) -> list[float]:
    if len(values) != 8 or not all(0 <= v <= 1 for v in values):
        raise ValueError("Invalid comparisons")
    scores = [0.0] * 8
    peak = 0.0
    for i, k in enumerate(sorted(range(8), key=lambda j: values[j])):
        peak = min(1.0, max(peak, (8 - i) * values[k]))
        scores[k] = peak
    return scores


def contrasts(group: Panel) -> Summary:
    summarize(group)
    pairs = [compare(group[p], group["16"]) for p in PHASES[:-1]]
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
            "ci95": intervals(group[p], group["16"]),
        }
        for p, x, a in zip(PHASES[:-1], pairs, corrected, strict=True)
    }


def selected(root: Path) -> str:
    return Policy(json.loads((root / "p16decision.json").read_text())["choice"]).mode


def inspect(root: Path, run: Run) -> tuple[dict[str, object], list[str]]:
    folder = root / run.name
    data = Dataset.load(root / run.bank if run.bank else root.parent / "data/Test.csv")
    meta = json.loads((folder / "metrics.json").read_text())
    measured = audit(data.source, folder)
    schema(
        len(data.questions),
        int(measured["calls"]),
        meta["empty_answers"],
        meta["questions_sha256"],
        data.checksums["questions"],
    )
    if run.mode != meta["mode"] or run.old != meta["source_run"]:
        raise ValueError("Run drift")
    snaps = Snapshot.load(folder)
    original = Snapshot.load(root / run.old) if run.old else snaps
    journal = [json.loads(line) for line in (folder / "routes.jsonl").read_text().splitlines()]
    validate_log(
        [q.id for q in data.questions],
        [r["id"] for r in journal],
        [r["visible"] for r in journal],
        [len(s.ids) for s in snaps],
    )
    if len(records(folder)) != len(snaps):
        raise ValueError("Missing confidences")
    builder = Policy(run.mode)
    counts = []
    for q, s, prior, r in zip(data.questions, snaps, original, journal, strict=True):
        hits = [SearchResult(t, 0, {}, d) for t, d in zip(s.texts, s.ids, strict=True)]
        length = len(prior.ids)
        if run.trim:
            old = [SearchResult(t, 0, {}, d) for t, d in zip(prior.texts, prior.ids, strict=True)]
            length = len(keep(Reference.parse(q.question).stem, old))
        check_replay(prior, s, length, run.name == "p16repeat")
        counts.append(verify_prompt(q, s, builder))
        if builder.choose(q, hits, 4096)[0] != r["route"]:
            raise ValueError("Incorrect route")
    return {
        "audit": measured,
        "metrics": meta,
        "peaks": peaks(folder),
        "peak_context": max(counts),
    }, [str(r["route"]) for r in journal]


def historical(root: Path, run: Run) -> dict[str, object]:
    data = Dataset.load(root / run.bank)
    info, tags = inspect(root, run)
    rows = read(data, root / run.name)
    key = run.name.removeprefix("p16")
    name = "primary" if key == "prev15" else key
    old = root / "p15checks"
    panel = load_panel(old, name)
    cache = json.loads((old / (name + ".json")).read_text())
    source = "p15ref15" if key == "prev15" else "p15" + key
    if audit(data.source, root / source) != cache["runs"]["15"]["audit"]:
        raise ValueError("Changed reference")
    earlier = "primary" if key == "prev14" else key
    prior = (
        cache
        if key == "prev15"
        else json.loads((root / "p14checks" / (earlier + ".json")).read_text())
    )
    sources = (
        tuple("p15ref" + k for k in PHASES[:6]) if key == "prev15" else panel_names(earlier)[1:]
    )
    for k, out in zip(PHASES[:6], sources, strict=True):
        if audit(data.source, root / out) != prior["runs"][k]["audit"]:
            raise ValueError("Changed archive")
    if key == "prev13":
        pairs = json.loads((root / run.bank / "pairs.json").read_text())
        rows = [
            evidence_status(x, s, [v.fact for v in decode(refs)], q.question)
            for x, s, refs, q in zip(
                rows, Snapshot.load(root / run.name), pairs, data.questions, strict=True
            )
        ]
    panel["16"] = rows
    return {
        "rows": panel,
        "summary": summarize(panel),
        "runs": {"16": info},
        "routes": Counter(tags),
        "case_routes": tags,
    }


def drift_counts(old: list[Snapshot], new: list[Snapshot]) -> dict[str, object]:
    pairs = list(zip(old, new, strict=True))
    if not pairs or any(a.key != b.key for a, b in pairs):
        raise ValueError("Mismatched snapshots")
    return {
        "changes": Counter(classify(a, b) for a, b in pairs),
        "answers": sum(a.answer != b.answer for a, b in pairs),
        "prompts": sum(a.prompt != b.prompt for a, b in pairs),
        "retrieval": sum(a.ids != b.ids or a.texts != b.texts for a, b in pairs),
    }


def validate_group(root: Path, batch: str, mode: str) -> dict[str, object]:
    run = plans(batch, mode)[0]
    data = Dataset.load(root / run.bank if run.bank else root.parent / "data/Test.csv")
    info, tags = inspect(root, run)
    phases = PHASES[-5:] if batch == "paired" else PHASES
    prefix = "p16alternate" if batch == "paired" else "p16ref"
    builders: list[Builder] = [
        prompt,
        select(42),
        policy("neg"),
        Specialist("lean"),
        Legacy("focus"),
        Natural("short"),
        Frozen("compact"),
        Policy("guard"),
    ]
    panel: Panel = {}
    runs: dict[str, object] = {"16": info}
    drift = {}
    current = Snapshot.load(root / run.name)
    for k, builder in zip(PHASES[:-1], builders, strict=True):
        if k not in phases or k == "guard" and batch == "official":
            continue
        ref = "p" + k + "public" if batch == "official" else prefix + k
        runs[k] = details(root, ref, data, builder)
        past = Snapshot.load(root / ref)
        drift[k] = drift_counts(past, current)
        if k == "guard":
            inspect(root, Run(run.bank, prefix + "11", ref, k))
        if batch != "official":
            panel[k] = read(data, root / ref)
    result: dict[str, object] = {"runs": runs, "routes": Counter(tags), "drift": drift}
    if batch == "official":
        if data.labels or any(
            json.loads((root / ("p" + k + "public") / "metrics.json").read_text())["accuracy"]
            is not None
            for k in PHASES
            if k != "guard"
        ):
            raise ValueError("Unexpected labels")
        return result
    panel["16"] = read(data, root / run.name)
    for group in panel.values():
        compare(panel["16"], group)
    result.update(
        rows=panel,
        case_routes=tags,
        summary=summarize(panel),
        formats=partition(panel, [x.kind for x in panel["16"]]),
    )
    if batch == "primary":
        matched = plans("matched", mode)[0]
        check, log = inspect(root, matched)
        aligned = read(data, root / matched.name)
        result["ablation"] = {
            "run": check,
            "routes": Counter(log),
            "aligned": asdict(describe(aligned)),
            "policy": asdict(compare(panel["guard"], aligned)),
            "search": asdict(compare(aligned, panel["16"])),
            "drift": drift_counts(Snapshot.load(root / matched.name), current),
        }
        result.update(
            tests=contrasts(panel),
            strata=partition(panel, json.loads((root / run.bank / "strata.json").read_text())),
            sizes=partition(panel, [str(len(q.options)) for q in data.questions]),
            by_route=partition(panel, tags),
        )
    return result


def write(out: Path, tag: str, result: dict[str, object]) -> None:
    (out / (tag + ".json")).write_text(json.dumps(result, default=asdict, indent=2) + "\n")
    print(tag, result.get("routes"), flush=True)


if __name__ == "__main__":
    root = Path("../runs")
    out = root / "p16checks"
    out.mkdir(exist_ok=True)
    p = argparse.ArgumentParser()
    p.add_argument(
        "batches", nargs="+", choices=["primary", "paired", "history", "official", "dev", "repeat"]
    )
    mode = selected(root)
    for batch in p.parse_args().batches:
        if batch == "history":
            for run in plans(batch, mode):
                write(out, run.name[3:], historical(root, run))
        elif batch in {"dev", "repeat"}:
            for run in plans(batch, mode):
                info, tags = inspect(root, run)
                write(out, run.name[3:], {"runs": {"16": info}, "routes": Counter(tags)})
        else:
            write(out, batch, validate_group(root, batch, mode))

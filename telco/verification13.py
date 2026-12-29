import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.balanced import prompt
from telco.candidates import Reference
from telco.complement12 import Specialist
from telco.contrast11 import effective
from telco.contrast12 import PANELS, assert_prefix, peaks
from telco.contrast13 import PHASES, calibration, partition, summarize
from telco.diagnose import Dataset
from telco.eleven import keep, policy
from telco.integrity13 import decode, evidence_status
from telco.reconcile import Snapshot, verify_prompt
from telco.reliability import records
from telco.runner import Builder
from telco.runner13 import chosen, plans
from telco.selection13 import adjusted
from telco.tenth import select
from telco.thirteen import Policy
from telco.validation import Result, read

HISTORY = ("prev9", "old120", "old80", "prev11", "prev12", "rewrite", "probes")


def names(name: str) -> tuple[str, ...]:
    if name == "primary":
        return ("p13blind", *("p13ref" + p for p in PHASES))
    if name == "official":
        return ("../data/Test.csv", *("p" + p + "public" for p in PHASES))
    prior = "primary" if name == "prev12" else name
    return (*PANELS[prior], "p13" + name)


def schema(n: int, calls: int, empty: int, actual: str, expected: str) -> None:
    if n <= 0 or n != calls or empty or actual != expected:
        raise ValueError("Invalid run")


def verify_snapshot(
    q: ChallengeQuestion, s: Snapshot, builder: Policy, visible: int, route: str
) -> int:
    if not 0 < visible <= len(s.ids):
        raise ValueError("Missing or fabricated evidence")
    trimmed = replace(s, ids=s.ids[:visible], texts=s.texts[:visible])
    count = verify_prompt(q, trimmed, builder)
    hits = [SearchResult(t, 0, {}, d) for t, d in zip(trimmed.texts, trimmed.ids, strict=True)]
    if builder.choose(q, hits, 4096)[0] != route:
        raise ValueError("Changed routing")
    return count


def check(root: Path, name: str) -> dict[str, object]:
    bank, *runs = names(name)
    data = Dataset.load(root / bank)
    ids = [q.id for q in data.questions]
    reference = Snapshot.load(root / runs[0])
    mode = chosen(root)
    alpha = json.loads((root / "p13decision.json").read_text())["alpha"]
    route_log = [
        json.loads(line) for line in (root / runs[-1] / "routes.jsonl").read_text().splitlines()
    ]
    if ids != [x["id"] for x in route_log]:
        raise ValueError("Route order")
    tags = [x["route"] for x in route_log]
    logs = records(root / runs[-1])
    router = Policy(mode)
    builders: list[Builder] = [prompt, select(42), policy("neg"), Specialist("lean"), router]
    checked: dict[str, object] = {}
    panel = {}
    previous = "primary" if name == "prev12" else name
    task = next((x for x in plans("history", mode) if x.name == runs[-1]), None)
    cached = json.loads((root / "p12checks" / (previous + ".json")).read_text()) if task else {}
    pairs = (
        json.loads((root / bank / "pairs.json").read_text())
        if name == "primary"
        else [[] for _ in ids]
    )
    paired = [bool(v) for v in pairs]
    for phase, run, builder in zip(PHASES, runs, builders, strict=True):
        folder = root / run
        stats = json.loads((folder / "metrics.json").read_text())
        record = audit(data.source, folder)
        schema(
            len(ids),
            int(record["calls"]),
            stats["empty_answers"],
            stats["questions_sha256"],
            data.checksums["questions"],
        )
        if task and phase != "13":
            if record["submission_sha256"] != cached["runs"][phase]["audit"]["submission_sha256"]:
                raise ValueError("Changed historical outputs")
            checked[phase] = cached["runs"][phase]
            panel[phase] = [Result(**x) for x in cached["raw"][phase]]
            continue
        if phase == "13" and stats["mode"] != mode:
            raise ValueError("Policy changed")
        snaps = Snapshot.load(folder)
        origins = Snapshot.load(root / task.old) if task else reference
        peak = changes = answers = prefix = 0
        limits = []
        for i, (q, s, original, start) in enumerate(
            zip(data.questions, snaps, origins, reference, strict=True)
        ):
            visible = len(s.ids)
            if task:
                assert_prefix(original, s)
                if s.ids != original.ids:
                    raise ValueError("Replay additions")
                if task.prefix:
                    hits = [SearchResult(t, 0, {}, d) for t, d in zip(s.texts, s.ids, strict=True)]
                    visible = len(keep(Reference.parse(q.question).stem, hits))
            limits.append(visible)
            if phase == "13":
                if route_log[i]["visible"] != visible:
                    raise ValueError("Visibility mismatch")
                count = verify_snapshot(q, s, router, visible, tags[i])
            else:
                count = verify_prompt(q, s, builder)
            peak = max(peak, count)
            changes += int(s.prompt != start.prompt)
            answers += int(s.answer != start.answer)
            prefix += int(s.ids[:5] != start.ids[:5])
        checked[phase] = {
            "metrics": stats,
            "audit": record,
            "peak_context": peak,
            "prefix_drift_vs9": prefix,
            "new_prompts_vs9": changes,
            "changed_answers_vs9": answers,
            "peaks": peaks(folder),
        }
        if name == "official":
            if stats["accuracy"] is not None or data.labels:
                raise ValueError("Unexpected test labels")
            continue
        original_rows = read(data, folder)
        panel[phase] = [
            evidence_status(effective(row, n), s, [src.fact for src in decode(refs)], q.question)
            for row, n, s, refs, q in zip(
                original_rows, limits, snaps, pairs, data.questions, strict=True
            )
        ]
    result: dict[str, object] = {
        "runs": checked,
        "routes": Counter(tags),
        "mean_confidence": mean(x.probability for x in logs),
    }
    if name == "official":
        if len(logs) != len(ids):
            raise ValueError("Incomplete confidence journal")
        return result
    current = panel["13"]
    result.update(
        raw=panel,
        summary=summarize(panel),
        formats=partition(panel, [x.kind for x in current]),
        route_scores=partition(panel, tags),
        case_routes=tags,
        confidence=calibration(logs, current, alpha),
        probabilities=[r.probability for r in logs],
        scaled=[r.probability for r in adjusted(logs, current, alpha)],
    )
    if name in {"primary", "prev11", "prev12"}:
        kinds = json.loads((root / bank / "strata.json").read_text())
        result["strata"] = partition(panel, kinds)
    if name == "primary":
        result["domains"] = partition(
            panel,
            [
                "paired"
                if b
                else "modal"
                if k in {"choice", "single", "double", "force"}
                else "general"
                for b, k in zip(paired, kinds, strict=True)
            ],
        )
        result["generator_topics"] = dict(
            Counter(k for k, r in zip(kinds, current, strict=True) if r.outcome == "generator")
        )
        result["confidence_by_type"] = {
            kind: calibration(
                [r for r, x in zip(logs, current, strict=True) if x.kind == kind],
                [x for x in current if x.kind == kind],
                alpha,
            )
            for kind in ("tf", "mc")
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("names", nargs="+", choices=[*HISTORY, "primary", "official"])
    args = p.parse_args()
    folder = args.root / "p13checks"
    folder.mkdir(exist_ok=True)
    for name in args.names:
        checked = check(args.root, name)
        (folder / (name + ".json")).write_text(json.dumps(checked, default=asdict, indent=2) + "\n")
        print(name, checked["routes"], flush=True)

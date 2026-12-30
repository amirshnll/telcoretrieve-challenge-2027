import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from telco.audit import audit
from telco.audit15 import rows
from telco.audit17 import extras
from telco.diagnose import Dataset
from telco.guard19 import policy
from telco.integrity13 import decode, evidence_status
from telco.reconcile import Snapshot
from telco.runner15 import Run
from telco.synthesis import Fact
from telco.validation import Result, describe, read
from telco.verify19 import alignment, compare_groups, inspect

LABELS = ("17s", "18a", "19")
Panel = dict[str, list[Result]]


def release(tokens: int, correct: list[int], both: int, history: int, equal: bool) -> bool:
    if tokens <= 0 or len(correct) != 4:
        raise ValueError("Missing tests")
    return tokens < 10000 and min(correct + [both, history]) >= 0 and equal


def adjust_pair(x: Result, s: Snapshot, facts: list[Fact], question: str) -> Result:
    if not facts:
        return x
    if len(facts) != 2:
        raise ValueError("Incomplete pair")
    if "\n\nQuestion: " + question not in s.prompt:
        body, sep, _ = s.prompt.rpartition("\n\n" + question)
        if not sep or not body:
            raise ValueError("Empty context")
        s = replace(s, prompt=f"Passages:\n{body}\n\nQuestion: {question}")
    return evidence_status(x, s, facts, question)


def values(data: Dataset, folder: Path) -> list[Result]:
    results = read(data, folder)
    bank = data.source.parent
    if bank.name == "p13blind":
        facts = [
            [x.fact for x in decode(pair)] for pair in json.loads((bank / "pairs.json").read_text())
        ]
    elif (bank / "extras.json").exists():
        facts = [
            [v.fact, other] if other else []
            for v, other in zip(rows(bank), extras(bank), strict=True)
        ]
    else:
        return results
    return [
        adjust_pair(x, s, refs, q.question)
        for x, s, refs, q in zip(results, Snapshot.load(folder), facts, data.questions, strict=True)
    ]


def summary(group: list[Result]) -> dict[str, object]:
    if not group:
        raise ValueError("Empty group")
    return {**asdict(describe(group)), "mean_tokens": mean(x.tokens for x in group)}


def paired(left: list[Result], right: list[Result]) -> dict[str, int]:
    for x, y in zip(left, right, strict=True):
        if (x.key, x.topic, x.family, x.kind) != (y.key, y.topic, y.family, y.kind) or (
            x.truth == y.truth
        ) != (x.kind == "tf"):
            raise ValueError("Unmatched variant")
    a, b = describe(left), describe(right)
    both = sum(x.correct and y.correct for x, y in zip(left, right, strict=True))
    return {
        "both": both,
        "lost": a.correct - both,
        "gained": b.correct - both,
        "neither": a.n - a.correct - b.correct + both,
    }


def stats(panel: Panel) -> dict[str, object]:
    return {
        "summary": {p: summary(panel[p]) for p in LABELS},
        "changes": {p: compare_groups(panel[p], panel["19"]) for p in LABELS[:2]},
        "formats": {
            k: {p: summary([x for x in panel[p] if x.kind == k]) for p in LABELS}
            for k in ("mc", "tf")
        },
    }


def references(run: Run) -> tuple[str, str]:
    if run.name in ("p19main", "p19alt"):
        return run.old[:-2] + "17s", run.old
    if run.name == "p19legacy":
        return "p18ref17s", run.old
    if run.name == "p19legacyalt":
        return "p18confirm/p18alt17s", run.old
    if run.old.startswith("a18"):
        return "p17control" + run.old[3:], run.old
    raise ValueError("Unknown control")


def evaluate(root: Path, run: Run) -> tuple[Panel, dict[str, object]]:
    data = Dataset.load(root / run.bank)
    ref, base = references(run)
    meta = inspect(root, run, data, policy(run.mode))
    snapshots = Snapshot.load(root / run.name)
    panel = {}
    for label, name in zip(LABELS, (ref, base, run.name), strict=True):
        audit(data.source, root / name)
        if label != "19":
            alignment(Snapshot.load(root / name), snapshots)
        panel[label] = values(data, root / name)
    return panel, {**stats(panel), "audit": meta}


def combine(panels: dict[str, Panel]) -> Panel:
    return {
        p: [replace(x, key=k + "-" + x.key) for k, g in panels.items() for x in g[p]]
        for p in LABELS
    }

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from telco.bank24 import KEYS
from telco.compare23 import paired
from telco.compare24 import paired_stats
from telco.compare26 import retrieval
from telco.decision27 import decision
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.integrity26 import verify
from telco.order27 import OUT, save
from telco.paired27 import consistent, sources
from telco.reconcile import Snapshot
from telco.report27 import effect, read
from telco.review import review
from telco.run27 import HISTORY, NAMES, panels
from telco.specialist27 import locked
from telco.study19 import Panel, summary, values
from telco.trial21 import ROOT
from telco.validation import Result, compare, intervals
from telco.verify19 import hits


def delta(before: list[Result], after: list[Result]) -> dict[str, object]:
    d = compare(before, after)
    return {"gained": d.gained, "lost": d.lost, "p": d.p_exact, "ci95": intervals(before, after)}


def score(group: list[Result]) -> dict[str, object]:
    return {
        **summary(group),
        "retrieval": retrieval(group),
        "kinds": {k: summary([x for x in group if x.kind == k]) for k in ("mc", "tf")},
        "topics": {
            t: summary([x for x in group if x.topic == t]) for t in sorted({x.topic for x in group})
        },
    }


def inspect(data: Dataset, base: Path, target: Path) -> dict[str, object]:
    policy = locked()
    policy.verify(data.source, target)
    if not (target / "score.json").is_file():
        review(data.source.parent, target)
    changes: Counter[str] = Counter()
    for q, x, y in zip(data.questions, Snapshot.load(base), Snapshot.load(target), strict=True):
        if consistent(x, y):
            if q.options:
                raise ValueError("Unexpected change to choice prompt")
            route = policy.decide(q, hits(y), 4096)[2]
            status = (
                "held"
                if x.answer == y.answer
                else "fixed"
                if y.answer == data.labels[q.id]
                else "lost"
            )
            changes[route + "." + status] += 1
    return {"changes": changes, **verify(data, target, Documents(DATABASE))}


def evaluate(key: str) -> None:
    src, base, target = sources(key)
    data = Dataset.load(src)
    info = inspect(data, base, target)
    group = read(key)
    rows = values(data, target)
    record: dict[str, object] = {
        **score(rows),
        "audit": info,
        "versus": {v: delta(group[v], rows) for v in NAMES},
    }
    if key in KEYS:
        parent = panels(key)[1]["25"]
        solo = ROOT / ("p27solo" + key)
        record["solo_audit"] = inspect(data, parent, solo)
        prompt = values(data, solo)
        record["solo"] = score(prompt)
        record["effects"] = effect(group["25"], group["27"], prompt, rows)
    save(key + "_specialist", record)
    print(key, record["correct"], info["changes"], flush=True)


def panel(key: str) -> Panel:
    src, _, target = sources(key)
    return {**read(key), "27s": values(Dataset.load(src), target)}


def finish() -> None:
    records = {}
    public = json.loads((OUT / "official.json").read_text())
    equivalence = json.loads((OUT / "specialist_equivalence.json").read_text())
    if sum(equivalence.values()) != 405:
        raise ValueError("Unverified public equivalence")
    prior = {key: panel(key) for key in HISTORY}
    for prefix in ("", "previous_", "older_"):
        a, b = (prior[prefix + k] if prefix else panel(k) for k in KEYS)
        first, second = a["27s"], b["27s"]
        records[prefix + "paired"] = {
            v: {**paired(a[v], b[v]), "to27s": paired_stats(a[v], b[v], first, second)} for v in a
        }
        if prefix:
            continue
        for v in NAMES:
            history = tuple(
                sum(r.correct for r in p["27s"]) - sum(r.correct for r in p[v])
                for p in prior.values()
            )
            gate = decision(public["passed"], a[v], b[v], first, second, history)
            save("specialist_gate_" + v, {**asdict(gate), "passed": gate.passed()})
    save("specialist_results", records)
    readings = [
        json.loads(line)
        for p in ROOT.glob("p27*/**/hardware.jsonl")
        for line in p.read_text().splitlines()
    ]
    peak = {k: max(r[k] for r in readings if k in r) for k in readings[0] if k != "seconds"}
    save("all_hardware", {"samples": len(readings), "peak": peak})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=[*KEYS, *HISTORY, "finish"])
    key = parser.parse_args().key
    if key == "finish":
        finish()
    else:
        evaluate(key)

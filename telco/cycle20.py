import argparse
import json
from dataclasses import replace
from pathlib import Path

from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.diagnose import DATABASE, Dataset
from telco.order20 import Panel, policy, stability, variations
from telco.phase20 import BASE, PREFIX
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.replay import Replay
from telco.runner import DATA
from telco.trial20 import run, unpack, write_set


def locations(label: str) -> tuple[str, str]:
    if label in BASE:
        return "p20primary" + label, "p20stress" + label
    if label not in PREFIX:
        raise ValueError("Invalid version")
    return PREFIX[label] + "primary", PREFIX[label] + "stress"


def accuracy(
    groups: list[Panel], gold: dict[str, str]
) -> dict[str, dict[str, dict[str, int]] | int]:
    initial, rows = groups[0]
    stats = stability(initial, rows, groups[1:])
    targets = {q.id: q.options[gold[q.id]] for q in initial}
    selected = set(targets)
    by_letter: dict[str, dict[str, int]] = {}
    correct = attempts = 0
    for qs, responses in groups:
        for q, x in zip(qs, responses, strict=True):
            target = targets[q.id]
            key = next(k for k, v in q.options.items() if v == target)
            record = by_letter.setdefault(key, {"correct": 0, "n": 0})
            ok = unpack(q, x) == target
            record["n"] += 1
            record["correct"] += int(ok)
            attempts += 1
            correct += int(ok)
            if not ok:
                selected.discard(q.id)
    return {
        **stats,
        "correct": correct,
        "attempts": attempts,
        "always": len(selected),
        "by_letter": by_letter,
    }


def load(root: Path, folder: str, data: Dataset) -> Panel:
    audit(data.source, root / folder)
    qs = []
    rows = []
    for q, x in zip(data.questions, Snapshot.load(root / folder), strict=True):
        if q.options:
            unpack(q, x)
            qs.append(q)
            rows.append(x)
    return qs, rows


def assess(root: Path, label: str, model: Meter) -> None:
    primary, stress = locations(label)
    data = Dataset.load(root / "p20bank/primary")
    before = load(root, primary, data)
    left, _ = before
    right, rotated = load(root, stress, Dataset.load(root / "p20bank/stress"))
    first = [
        ChallengeQuestion(q.id, r.question, r.options) for q, r in zip(left, right, strict=True)
    ]
    changed = [replace(x, key=q.id) for q, x in zip(left, rotated, strict=True)]
    panels = [before, (first, changed)]
    folder = root / ("p20cycle" + label)
    folder.mkdir()
    engine = policy(root, label)
    search = Replay(DATABASE, root / primary / "trace.jsonl", data.source)
    for i, qs in enumerate(variations(left, first)[1:], 1):
        path = folder / f"set{i}.csv"
        write_set(path, qs)
        predictions = run(path, folder / str(i), model, search, engine)
        panels.append((qs, predictions))
    result = accuracy(panels, data.labels)
    if result["attempts"] != 410 or result["n"] != 100:
        raise ValueError("Unmatched items")
    (folder / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(label, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    names = parser.parse_args().names
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for name in names:
        assess(Path("../runs"), name, model)

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.confirm18 import check_policy
from telco.diagnose import Dataset
from telco.phase18 import Archive, combine, historical
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.runner import DATA
from telco.runner15 import Run
from telco.runner18 import evaluate, plans
from telco.verify16 import drift_counts, write
from telco.verify17 import ensure_equal
from telco.verify18 import BASE, PHASES, inspect, validate


def batch_plan(root: Path, batch: str) -> tuple[Path, list[Run]]:
    if batch not in ("official", "history", "live"):
        raise ValueError("Invalid batch")
    runs = plans(batch, "align")
    if batch == "live":
        return root / "p18confirm", runs
    return root, [replace(r, name="a18" + r.name[3:]) for r in runs]


def check_inputs(n: int, labels: bool, calls: int) -> None:
    if n != 100 or labels or calls != n:
        raise ValueError("Unexpected official input or call count")


def summarize_history(totals: dict[str, int], count: int) -> dict[str, int]:
    if (
        count != 1820
        or set(totals) != set(PHASES)
        or not all(0 <= v <= count for v in totals.values())
    ):
        raise ValueError("Incomplete history")
    return {p: totals["18"] - totals[p] for p in BASE}


def official(root: Path, run: Run) -> dict[str, object]:
    data = Dataset.load(DATA / "Test.csv")
    info, tags = inspect(root, run, data)
    now = root / run.name
    current = audit(data.source, now)
    check_inputs(len(data.questions), bool(data.labels), int(current["calls"]))
    stats = {}
    for prev in ("p16public", "p18public17s", "p18public"):
        path = root / prev
        old = audit(data.source, path)
        drift = drift_counts(Snapshot.load(path), Snapshot.load(now))
        key = "submission_sha256"
        ensure_equal(drift, str(old[key]), str(current[key]))
        stats[prev] = drift
    return {"run": info, "drift": stats, "routes": Counter(tags)}


def report(root: Path) -> dict[str, object]:
    folder = root / "p18confirm"
    check_policy(folder)
    archive = Archive(folder)
    groups = archive.history()
    merged = combine(groups)
    totals = {p: sum(x.correct for x in merged[p]) for p in PHASES}
    delta = summarize_history(totals, len(merged["18"]))
    run = batch_plan(root, "official")[1][0]
    live = batch_plan(root, "live")[1][0]
    return {
        "candidate": "18a",
        "mode": "align",
        "history": historical(groups),
        "correct_delta": delta,
        "official": official(root, run),
        "live": validate(folder, "live", live),
    }


if __name__ == "__main__":
    root = Path("../runs")
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["live", "history", "official", "report"])
    task = parser.parse_args().task
    if task == "report":
        obj = report(root)
        (root / "p18candidate.json").write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
        print(obj["correct_delta"])
    else:
        base, runs = batch_plan(root, task)
        if task != "official":
            check_policy(root / "p18confirm")
        set_all_seeds(1234)
        model = Meter.load(DATA / "gemma", "cuda:0")
        for run in runs:
            evaluate(base, run, model)
            if task != "official":
                info = validate(base, task, run)
                write(root / "p18confirm/p18checks", run.name[3:], info)

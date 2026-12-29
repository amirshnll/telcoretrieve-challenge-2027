import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.diagnose import Dataset
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.runner import DATA
from telco.runner15 import Run
from telco.runner16 import evaluate
from telco.validation import Result, compare, read
from telco.verify16 import drift_counts, inspect, selected


def manifest(original: Path, subset: Path) -> int:
    lines = original.read_text().splitlines()
    frozen = [s for s in lines if not s.endswith("  tests/test_verify16.py")]
    if not frozen or len(frozen) + 1 != len(lines) or frozen != subset.read_text().splitlines():
        raise ValueError("Unexpected change to freeze scope")
    return len(frozen)


def parity(
    first: list[Snapshot], next_run: list[Snapshot], old: str, new: str
) -> dict[str, object]:
    drift = drift_counts(first, next_run)
    return {
        **drift,
        "identical_hash": old == new,
        "exact": bool(old) and old == new and first == next_run,
    }


def intersections(
    before: list[Result], after: list[Result], labels: list[str]
) -> dict[str, dict[str, object]]:
    compare(before, after)
    bins: dict[str, list[int]] = defaultdict(list)
    for i, (r, label) in enumerate(zip(after, labels, strict=True)):
        bins[label + "." + r.kind].append(i)
    output: dict[str, dict[str, object]] = {}
    for key, idx in bins.items():
        effect = compare([before[i] for i in idx], [after[i] for i in idx])
        output[key] = {
            "n": len(idx),
            "gained": effect.gained,
            "lost": effect.lost,
            "before": asdict(effect.old),
            "after": asdict(effect.new),
        }
    return output


def proof(root: Path, run: Run) -> dict[str, object]:
    count = manifest(root / "p16locked.sha256", root / "p16inference.sha256")
    data = Dataset.load(root / run.bank)
    primary = root / "p16ref16"
    base = Snapshot.load(primary)
    digest = str(audit(data.source, primary)["submission_sha256"])
    info, tags = inspect(root, run)
    tests = {}
    for name in (run.name, "p16repeat"):
        folder = root / name
        actual = str(audit(data.source, folder)["submission_sha256"])
        tests[name] = parity(base, Snapshot.load(folder), digest, actual)
    strata = json.loads((root / run.bank / "strata.json").read_text())
    rows = read(data, primary)
    cells = {
        name: intersections(read(data, root / ("p16ref" + name)), rows, strata)
        for name in ("13", "15", "guard")
    }
    return {
        "frozen_files": count,
        "checks": tests,
        "run": info,
        "crossed": cells,
        "routes": len(tags),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["run", "check"])
    root = Path("../runs")
    plan = Run("p16blind", "", "p16live", selected(root))
    if p.parse_args().step == "run":
        set_all_seeds(1234)
        evaluate(root, plan, Meter.load(DATA / "gemma", "cuda:0"))
    else:
        result = proof(root, plan)
        print(result["checks"])
        (root / "p16proof.json").write_text(json.dumps(result, indent=2) + "\n")

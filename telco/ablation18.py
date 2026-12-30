import json
from dataclasses import replace
from pathlib import Path

from telco.audit16 import stability
from telco.controls17 import routes
from telco.diagnose import Dataset
from telco.phase14 import impact
from telco.phase18 import Archive
from telco.reconcile import Snapshot
from telco.runner18 import plans, selected
from telco.transfer18 import shift
from telco.verify18 import contrast, inspect, outcomes, partition, summary


def audit_change(a: Snapshot, b: Snapshot, first: str, second: str) -> None:
    change = shift(a, b)
    if second != "compare_quantity" and (first != second or change != "same"):
        raise ValueError("Non-numeric behavior changed")


def analyze(root: Path) -> dict[str, object]:
    if selected(root) != "units":
        raise ValueError("Expected conversion experiment")
    result: dict[str, object] = {"design": "Post hoc diagnostic excluding unit comparisons"}
    variants = []
    archive = Archive(root)
    for batch in ("main", "alt"):
        trial = plans(batch, "align")[1]
        control = replace(trial, name=trial.name + "align")
        data = Dataset.load(root / control.bank)
        info, tags = inspect(root, control, data)
        previous = archive.panel(batch)
        x, y = root / control.name, root / trial.name
        for a, b, i, j in zip(Snapshot.load(x), Snapshot.load(y), tags, routes(y), strict=True):
            audit_change(a, b, i, j)
        candidate = outcomes(data, x)
        variants.append(candidate)
        panel = {**previous, "18": candidate}
        checked = summary(panel, tags)
        strata = json.loads((root / trial.bank / "strata.json").read_text())
        result[batch] = {
            "run": info,
            "summary": checked["summary"],
            "formats": checked["formats"],
            "strata": partition(panel, strata),
            "comparisons": contrast(panel),
            "units_effect": impact(candidate, previous["18"]),
        }
    result["robustness"] = stability(variants[0], variants[1])
    return result


if __name__ == "__main__":
    root = Path("../runs")
    info = analyze(root)
    (root / "p18ablation.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info["robustness"])

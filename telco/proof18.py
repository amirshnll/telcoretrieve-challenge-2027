import json
from collections import Counter
from math import isfinite
from pathlib import Path

from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.audit16 import stability
from telco.confirm18 import check_policy
from telco.diagnose import Dataset
from telco.eighteen import Policy
from telco.phase18 import Archive, absolute, csv_rows
from telco.reconcile import Snapshot
from telco.transfer18 import category, shift
from telco.verify16 import Panel
from telco.verify18 import BASE, PHASES, summarize


def verdict(correct: list[int], lower: list[float], formats: list[int], robust: list[int]) -> str:
    if (
        [len(g) for g in (correct, lower, formats, robust)] != [2, 2, 4, 2]
        or not all(isfinite(x) for x in lower)
        or not all(0 <= n <= 200 for n in correct)
    ):
        raise ValueError("Missing comparisons")
    passed = min(correct) > 180 and min(lower) > 0 and min(formats + robust) >= 0
    return "candidate" if passed else "retain"


def parity(a: list[Snapshot], b: list[Snapshot]) -> dict[str, int]:
    result = Counter(shift(x, y) for x, y in zip(a, b, strict=True))
    return {"prompts": result["answer"] + result["prompt"], "answers": result["answer"]}


def changes(a: Panel, b: Panel) -> dict[str, dict[str, int]]:
    summarize(a)
    summarize(b)
    return {p: stability(a[p], b[p]) for p in PHASES}


def official(root: Path) -> dict[str, object]:
    data = Dataset.load(root.parent / "data/Test.csv")
    if data.labels:
        raise ValueError("Unexpected labels")
    names = ("p16public", "p18public17s", "p18public")
    runs = {k: audit(data.source, root / k) for k in names}
    anchor, old, trial = (Snapshot.load(root / k) for k in names)
    counts: Counter[str] = Counter()
    changed = 0
    for q, s in zip(data.questions, old, strict=True):
        hits = [SearchResult(t, 0, {}, d) for t, d in zip(s.texts, s.ids, strict=True)]
        name, p = Policy("align").choose(q, hits, 4096)
        changed += int(p.input_prompt != s.prompt)
        counts[category(name)] += 1
    return {
        "audits": runs,
        "vs16": parity(anchor, trial),
        "vs17s": parity(old, trial),
        "align_prompt_differences": changed,
        "align_routes": counts,
    }


def confirmation(root: Path) -> dict[str, object]:
    folder = root / "p18confirm"
    check_policy(folder)
    archive = Archive(folder)
    a, b = archive.panel("main"), archive.panel("alt")
    robust = changes(a, b)
    main = json.loads((archive.path / "main.json").read_text())
    lower = [float(main["tests"][p]["ci95"]["score"][0]) for p in BASE]
    formats = [
        main["formats"][f]["18"]["correct"] - main["formats"][f][k]["correct"]
        for k in BASE
        for f in ("mc", "tf")
    ]
    paired = [robust["18"]["both_correct"] - robust[k]["both_correct"] for k in BASE]
    correct = [sum(x.correct for x in group["18"]) for group in (a, b)]
    decision = verdict(correct, lower, formats, paired)
    csv_rows(folder, archive)
    return {
        "mode": "align",
        "gate": {
            "decision": decision,
            "correct": correct,
            "score_lower_bounds": lower,
            "formats": formats,
            "robustness": paired,
        },
        "main": archive.info("main"),
        "alt": archive.info("alt"),
        "robust": robust,
        "quality": json.loads((folder / "p18blind/manifest.json").read_text()),
        "accuracy_ci95": {p: absolute(a[p]) for p in PHASES},
        "official": official(root),
    }


if __name__ == "__main__":
    root = Path("../runs")
    info = confirmation(root)
    (root / "p18proof.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(info["gate"], info["robust"], info["official"])

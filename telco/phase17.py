import csv
import json
from collections import Counter
from dataclasses import asdict, replace
from math import isfinite
from pathlib import Path
from statistics import median

from telco.audit16 import stability
from telco.audit17 import distance
from telco.coverage16 import overlap
from telco.diagnose import Dataset
from telco.language14 import parse
from telco.phase14 import impact
from telco.reconcile import Snapshot
from telco.runner17 import plans
from telco.validation import Result, describe
from telco.verify16 import Panel
from telco.verify17 import BASE, PHASES, contrasts, partition, summarize, transitions

HISTORY = tuple(str(n) for n in range(9, 17))
CONTROL = "17s"


def decision(
    lower: list[float],
    formats: list[int],
    history: list[int],
    robust: list[int],
    equality: list[bool],
) -> str:
    if [len(g) for g in (lower, formats, history, robust, equality)] != [2, 4, 8, 2, 2] or not all(
        isfinite(x) for x in lower
    ):
        raise ValueError("Incomplete decision")
    if min(lower) > 0 and min(formats + history + robust) >= 0 and all(equality):
        return "candidate"
    return "retain"


def aggregate(panels: dict[str, Panel]) -> Panel:
    if not panels:
        raise ValueError("Missing panels")
    for group in panels.values():
        transitions(group)
    return {
        p: [replace(x, key=k + "-" + x.key) for k, g in panels.items() for x in g[p]]
        for p in PHASES
    }


def breakdown(group: Panel) -> dict[str, dict[str, int | float]]:
    transitions(group)
    return {"vs" + k: impact(group[k], group["17"]) for k in BASE}


def banding(value: float | None) -> str:
    if value is None:
        return "short"
    if not 0 <= value <= 1:
        raise ValueError("Invalid overlap")
    return "low" if value < 0.6 else "partial" if value < 0.86 else "high"


def routing(tags: list[str]) -> Counter[str]:
    result: Counter[str] = Counter()
    for t in tags:
        if t.startswith("semantic_"):
            result["semantic"] += 1
        elif t.startswith(("align_", "direct_")) or t == "sentence":
            result["direct"] += 1
        elif t.startswith("guard_"):
            result["guard"] += 1
        elif t == "protect_actor":
            result["protected"] += 1
        elif t in ("joint", "citation", "joint_fallback", "fallback"):
            result[t] += 1
        else:
            raise ValueError("Unknown route")
    return result


def coverage(data: Dataset, folder: Path, panel: Panel | None) -> dict[str, object]:
    journal = [json.loads(line) for line in (folder / "routes.jsonl").read_text().splitlines()]
    values = []
    formats: dict[str, list[str]] = {"mc": [], "tf": []}
    for q, s, e in zip(data.questions, Snapshot.load(folder), journal, strict=True):
        if q.id != e["id"] or q.id != s.key:
            raise ValueError("Different tasks")
        values.append(overlap(parse(q.question).stem, s.texts))
        formats["mc" if q.options else "tf"].append(e["route"])
    bins = [banding(v) for v in values]
    valid = [v for v in values if v is not None]
    tags = [e["route"] for e in journal]
    info: dict[str, object] = {
        "n": len(tags),
        "routes": routing(tags),
        "formats": {k: routing(v) for k, v in formats.items()},
        "intents": Counter(e["intent"] for e in journal),
        "bins": Counter(bins),
        "median_overlap": median(valid) if valid else None,
    }
    if panel:
        strata = json.loads((data.source.parent / "strata.json").read_text())
        info["by_overlap"] = partition(panel, bins)
        info["task_intents"] = {
            k: Counter(e["intent"] for e, t in zip(journal, strata, strict=True) if t == k)
            for k in sorted(set(strata))
        }
    return info


class Checks:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.folder = root / "p17checks"

    def read(self, name: str) -> dict[str, object]:
        value: dict[str, object] = json.loads((self.folder / (name + ".json")).read_text())
        return value

    def panel(self, name: str) -> Panel:
        raw = json.loads((self.folder / (name + ".json")).read_text())
        group = {k: [Result(**x) for x in cases] for k, cases in raw["rows"].items()}
        if summarize(group) != raw["summary"]:
            raise ValueError("Changed metrics")
        return group

    def single(self, name: str) -> list[Result]:
        raw = json.loads((self.folder / (name + ".json")).read_text())
        return [Result(**x) for x in raw["rows"]]

    def clean(self, name: str) -> dict[str, object]:
        return {k: v for k, v in self.read(name).items() if k not in ("rows", "case_routes")}

    def history(self, stable: bool) -> dict[str, Panel]:
        parts = {}
        for run in plans("history", "focused"):
            k = run.name[3:]
            g = self.panel(k)
            if stable:
                g["17"] = self.single("control" + k)
            parts[k] = g
        parts["prev10"] = aggregate({k: parts.pop(k) for k in ("old120", "old80")})
        return {k: parts["prev" + k] for k in HISTORY}


def history_stats(panels: dict[str, Panel]) -> dict[str, object]:
    merged = {**panels, "all": aggregate(panels)}
    return {
        k: {"summary": summarize(g), "transitions": transitions(g), "impact": breakdown(g)}
        for k, g in merged.items()
    }


def csv_rows(out: Path, checks: Checks, groups: dict[str, Panel]) -> None:
    with (out / "paired.csv").open("w") as a, (out / "errors.csv").open("w") as b:
        paired, errors = csv.writer(a), csv.writer(b)
        fields = ["set", "case", "task", "format", "route"]
        paired.writerow([*fields, "truth", *groups["primary"]])
        errors.writerow(
            [
                *fields,
                "phase",
                "truth",
                "answer",
                "outcome",
                "rank",
                "support",
                "retained",
                "tokens",
            ]
        )
        for name, g in groups.items():
            bank = "p17blind" if name == "primary" else "p17rewrite"
            strata = json.loads((checks.root / bank / "strata.json").read_text())
            tags = json.loads((checks.folder / (name + ".json")).read_text())["case_routes"]
            ctrl = "stable" if name == "primary" else "controlalt17"
            other = json.loads((checks.folder / (ctrl + ".json")).read_text())["case_routes"]
            for i, (tag, alt, k, obs) in enumerate(
                zip(tags, other, strata, zip(*g.values(), strict=True), strict=True)
            ):
                row = obs[0]
                prefix = [name, i + 1, k, row.kind]
                paired.writerow([*prefix, tag, row.truth, *(r.answer for r in obs)])
                for phase, x in zip(g, obs, strict=True):
                    if not x.correct:
                        route = tag if phase == "17" else alt if phase == CONTROL else ""
                        errors.writerow(
                            [
                                *prefix,
                                route,
                                phase,
                                x.truth,
                                x.answer,
                                x.outcome,
                                x.rank,
                                x.support,
                                x.retained,
                                x.tokens,
                            ]
                        )


def report(root: Path, out: Path) -> None:
    checks = Checks(root)
    a, b = checks.panel("primary"), checks.panel("paired")
    c = {**a, "17": checks.single("stable")}
    d = {**b, "17": checks.single("controlalt17")}
    history = checks.history(False)
    control = checks.history(True)
    robust = {k: stability(a[k], b[k]) for k in PHASES}
    robust[CONTROL] = stability(c["17"], d["17"])
    main = json.loads((checks.folder / "primary.json").read_text())
    lower = [float(main["tests"][k]["ci95"]["score"][0]) for k in BASE]
    formats = [
        main["formats"][f]["17"]["correct"] - main["formats"][f][k]["correct"]
        for k in BASE
        for f in ("mc", "tf")
    ]
    gains = [int(impact(g["13"], g["17"])["net"]) for g in history.values()]
    paired = [robust["17"]["both_correct"] - robust[k]["both_correct"] for k in BASE]
    equality = [checks.read(k)["equal"] is True for k in ("repeat", "live")]
    gate = decision(lower, formats, gains, paired, equality)
    matched = checks.single("matched")
    parsed = {
        k: checks.clean(k) for k in ("primary", "paired", "official", "live", "repeat", "matched")
    }
    coverage_data = {}
    scores: dict[str, Counter[str]] = {}
    for key in ("primary", "paired", "official"):
        run = plans(key, "focused")[0]
        data = Dataset.load(root / run.bank if run.bank else root.parent / "data/Test.csv")
        panel = {"primary": a, "paired": b}.get(key)
        coverage_data[key] = coverage(data, root / run.name, panel)
        scores[key] = Counter(
            json.loads(line)["intent"]
            for line in (root / run.name / "routes.jsonl").read_text().splitlines()
        )
    stable = {}
    for name, panel, ref, bank in (("primary", c, a, "p17blind"), ("paired", d, b, "p17rewrite")):
        labels = json.loads((root / bank / "strata.json").read_text())
        stable[name] = {
            "summary": summarize(panel)["17"],
            "formats": partition(panel, [x.kind for x in panel["17"]]),
            "strata": partition(panel, labels),
            "tests": contrasts(panel),
            "semantic_effect": impact(panel["17"], ref["17"]),
        }
    result = {
        "selection": json.loads((root / "p17decision.json").read_text()),
        "gate": {
            "decision": gate,
            "lower": lower,
            "formats": formats,
            "history": gains,
            "robust": paired,
            "equality": equality,
        },
        "quality": json.loads((root / "p17quality.json").read_text()),
        "coverage": coverage_data,
        "semantic_tv": {k: distance(v, scores["official"]) for k, v in scores.items()},
        "robustness": robust,
        "controlled": {
            "without_semantic": stable,
            "history": history_stats(control),
            "matched": asdict(describe(matched)),
            "policy": impact(a["16"], matched),
            "sparse_effect": impact(matched, a["17"]),
        },
        "history": history_stats(history),
        **parsed,
        "logs": {
            k.stem: checks.clean(k.stem)
            for k in sorted(checks.folder.glob("*.json"))
            if k.stem not in parsed
        },
    }
    out.mkdir(exist_ok=True)
    csv_rows(out, checks, {"primary": {**a, CONTROL: c["17"]}, "paired": {**b, CONTROL: d["17"]}})
    (out / "evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["gate"], robust)
    print("control", stable["primary"]["summary"])


if __name__ == "__main__":
    root = Path("../runs")
    report(root, root / "p17results")

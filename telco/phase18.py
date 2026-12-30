import csv
import json
from collections import Counter, defaultdict
from dataclasses import replace
from math import isfinite
from pathlib import Path

import numpy as np

from telco.audit16 import stability
from telco.eighteen import MODES
from telco.phase14 import impact
from telco.runner18 import plans, selected
from telco.validation import Result, compare, describe
from telco.verify16 import Panel
from telco.verify18 import BASE, PHASES, contrast, partition, summarize


def gate(
    correct: int,
    lower: list[float],
    formats: list[int],
    paired: list[int],
    history: list[int],
    equal: list[bool],
) -> str:
    if (
        not 0 <= correct <= 200
        or [len(g) for g in (lower, formats, paired, history, equal)] != [2, 4, 2, 2, 2]
        or not all(isfinite(x) for x in lower)
    ):
        raise ValueError("Invalid evidence for release")
    passed = (
        correct > 180 and min(lower) > 0 and min(formats + paired + history) >= 0 and all(equal)
    )
    return "candidate" if passed else "retain"


def combine(groups: dict[str, Panel]) -> Panel:
    if not groups:
        raise ValueError("Missing groups")
    for g in groups.values():
        summarize(g)
    return {
        p: [replace(x, key=k + "-" + x.key) for k, g in groups.items() for x in g[p]]
        for p in PHASES
    }


def absolute(group: list[Result]) -> tuple[float, float]:
    compare(group, group)
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for x in group:
        row = counts[x.family]
        row[0] += 1
        row[1] += x.correct
    rng = np.random.default_rng(180427)
    n = len(counts)
    weights = rng.multinomial(n, [1 / n] * n, size=20000)
    total, right = (weights @ np.array(list(counts.values()))).T
    values = 100 * right / total
    lo = np.quantile(values, 0.025)
    hi = np.quantile(values, 0.975)
    return float(lo), float(hi)


def transitions(before: list[Result], after: list[Result]) -> dict[str, int]:
    compare(before, after)
    counts: Counter[str] = Counter()
    for a, b in zip(before, after, strict=True):
        if a.correct and not b.correct:
            counts["introduced_" + b.outcome] += 1
        if b.correct and not a.correct:
            counts["fixed_" + a.outcome] += 1
    return dict(counts)


class Archive:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / "p18checks"

    def info(self, name: str) -> dict[str, object]:
        value: dict[str, object] = json.loads((self.path / (name + ".json")).read_text())
        return {k: v for k, v in value.items() if k not in ("rows", "case_routes")}

    def panel(self, name: str) -> Panel:
        raw = json.loads((self.path / (name + ".json")).read_text())
        group = {k: [Result(**x) for x in raw["rows"][k]] for k in PHASES}
        if summarize(group) != raw["summary"]:
            raise ValueError("Stale summary")
        return group

    def history(self) -> dict[str, Panel]:
        parts = {r.name[3:]: self.panel(r.name[3:]) for r in plans("history", "stable")}
        parts["prev10"] = combine({k: parts.pop(k) for k in ("old120", "old80")})
        return {str(k): parts["prev" + str(k)] for k in range(9, 17)}

    def development(self) -> dict[str, object]:
        decision = json.loads((self.root / "p18decision.json").read_text())
        modes = {}
        for m in MODES:
            a, b = (self.panel(k + m) for k in ("first", "second"))
            first, second = a["18"], b["18"]
            pair = stability(first, second)
            observed = [
                sum(x.correct for x in first + second),
                sum(x.correct and x.kind == "tf" for x in first + second),
                pair["both_correct"],
                sum(x.tokens for x in first + second),
            ]
            if decision["scores"][m] != observed:
                raise ValueError("Choice mismatch")
            modes[m] = {"main": summarize(a), "alt": summarize(b), "robust": pair}
        return {"mode": selected(self.root), "variants": modes, "decision": decision}


def historical(groups: dict[str, Panel]) -> dict[str, object]:
    return {
        k: {
            "summary": summarize(g),
            "formats": partition(g, [x.kind for x in g["18"]]),
            "change": {p: impact(g[p], g["18"]) for p in BASE},
        }
        for k, g in {**groups, "all": combine(groups)}.items()
    }


def csv_rows(out: Path, archive: Archive) -> None:
    with (out / "paired.csv").open("w") as a, (out / "errors.csv").open("w") as b:
        all_rows, errors = csv.writer(a), csv.writer(b)
        fields = ["set", "case", "task", "format", "phase18_route"]
        all_rows.writerow([*fields, "truth", *PHASES])
        errors.writerow(
            [
                *fields,
                "version",
                "truth",
                "answer",
                "outcome",
                "rank",
                "support",
                "retained",
                "tokens",
            ]
        )
        for name, bank in (("main", "p18blind"), ("alt", "p18rewrite")):
            g = archive.panel(name)
            strata = json.loads((archive.root / bank / "strata.json").read_text())
            tags = json.loads((archive.path / (name + ".json")).read_text())["case_routes"]
            groups = zip(*(g[p] for p in PHASES), strict=True)
            for i, (tag, k, obs) in enumerate(zip(tags, strata, groups, strict=True), 1):
                prefix = [name, i, k, obs[0].kind, tag]
                all_rows.writerow([*prefix, obs[0].truth, *(x.answer for x in obs)])
                for phase, x in zip(PHASES, obs, strict=True):
                    if not x.correct:
                        errors.writerow(
                            [
                                *prefix,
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
    archive = Archive(root)
    a, b = archive.panel("main"), archive.panel("alt")
    history = archive.history()
    pooled = combine(history)
    if {len(g["18"]) for g in (a, b)} != {200} or len(pooled["18"]) != 1820:
        raise ValueError("Incomplete evaluation")
    robust = {k: stability(a[k], b[k]) for k in PHASES}
    main = json.loads((archive.path / "main.json").read_text())
    if main["tests"] != json.loads(json.dumps(contrast(a))):
        raise ValueError("Changed tests")
    lower = [float(main["tests"][k]["ci95"]["score"][0]) for k in BASE]
    formats = [
        main["formats"][f]["18"]["correct"] - main["formats"][f][k]["correct"]
        for k in BASE
        for f in ("mc", "tf")
    ]
    gains = [int(impact(pooled[k], pooled["18"])["net"]) for k in BASE]
    pairs = [robust["18"]["both_correct"] - robust[k]["both_correct"] for k in BASE]
    equal = [archive.info(k)["equal"] is True for k in ("repeat", "live")]
    correct = describe(a["18"]).correct
    decision = gate(correct, lower, formats, pairs, gains, equal)
    checks = {
        "decision": decision,
        "correct": correct,
        "above_90": correct > 180,
        "score_lower_bounds": lower,
        "formats": formats,
        "paired": pairs,
        "history": gains,
        "equality": equal,
    }
    checksums = {}
    for name in ("main", "alt", "official"):
        obj = json.loads((archive.path / (name + ".json")).read_text())
        for p in PHASES:
            record = obj["runs"][p]["audit"]
            if record["calls"] != record["rows"] or record["rows"] != (
                100 if name == "official" else 200
            ):
                raise ValueError("Incorrect call count")
            if name != "official" and record["tokens"] != obj["summary"][p]["tokens"]:
                raise ValueError("Cost mismatch")
        checksums[name] = obj["runs"]["18"]["audit"]["submission_sha256"]
    result = {
        "gate": checks,
        "checksums": checksums,
        "development": archive.development(),
        "quality": json.loads((root / "p18quality.json").read_text()),
        "robustness": robust,
        "history": historical(history),
        "accuracy_ci95": {p: absolute(a[p]) for p in PHASES},
        "errors_changed": {p: transitions(a[p], a["18"]) for p in BASE},
        "rotation": json.loads((root / "p18rotation.json").read_text()),
        "timing_and_audits": {
            r.name: archive.info(r.name[3:])["run"]
            for t in ("history", "dev")
            for r in plans(t, selected(root))
        },
        **{k: archive.info(k) for k in ("main", "alt", "live", "repeat", "official")},
    }
    out.mkdir(exist_ok=True)
    csv_rows(out, archive)
    (out / "evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(checks, robust, flush=True)
    print(summarize(a), flush=True)


if __name__ == "__main__":
    root = Path("../runs")
    report(root, root / "p18results")

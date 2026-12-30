import csv
import json
from dataclasses import dataclass
from pathlib import Path

from telco.audit import audit
from telco.audit19 import gate
from telco.confirm19 import counts, integrity, profile
from telco.study19 import LABELS, Panel, combine, paired, stats, summary
from telco.validation import Result, compare

HISTORY = tuple("prev" + str(n) for n in range(9, 17))
KEYS = ("p19", "b19", "c19")
NAMES = ("19a", "19b", "19c")


def savings(before: int, after: int) -> dict[str, float]:
    if min(before, after) <= 0:
        raise ValueError("Invalid token count")
    gain = 30 * 85000 * (1 / (85000 + after) - 1 / (85000 + before))
    return {
        "saved": before - after,
        "percent": 100 * (before - after) / before,
        "gain_if_equal": gain,
        "break_even_pp": gain / 0.7,
    }


def subset(panel: Panel) -> Panel:
    before, after = panel["18a"], panel["19"]
    compare(before, after)
    if any(
        b.tokens > a.tokens or (b.tokens == a.tokens and a.answer != b.answer)
        for a, b in zip(before, after, strict=True)
    ):
        raise ValueError("Unexplained answer or cost drift")
    mask = [b.tokens < a.tokens for a, b in zip(before, after, strict=True)]
    return {p: [x for x, v in zip(panel[p], mask, strict=True) if v] for p in LABELS}


def transition(panel: Panel) -> dict[str, object]:
    selected = subset(panel)
    n = len(selected["19"])
    return {
        **profile(panel),
        "reduced": n,
        "on_reduced": counts(selected),
        "total": len(panel["19"]),
    }


def check_history(panel: Panel) -> None:
    if (
        any(len(panel[p]) != 1820 for p in LABELS)
        or counts(panel)["18a"] != 1635
        or counts(panel)["17s"] != 1634
    ):
        raise ValueError("Historical control mismatch")


@dataclass(frozen=True)
class DatasetReport:
    path: Path

    def load(self, name: str) -> dict[str, object]:
        value: dict[str, object] = json.loads((self.path / (name + ".json")).read_text())
        return {k: v for k, v in value.items() if k != "rows"}

    def panel(self, name: str) -> Panel:
        obj = json.loads((self.path / (name + ".json")).read_text())
        group = {p: [Result(**x) for x in obj["rows"][p]] for p in LABELS}
        if {p: summary(group[p]) for p in LABELS} != obj["summary"]:
            raise ValueError("Incorrect score")
        return group

    def history(self) -> dict[str, Panel]:
        parts = {n: self.panel(n) for n in HISTORY if n != "prev10"}
        parts["prev10"] = combine({k: self.panel(k) for k in ("old120", "old80")})
        return {n: parts[n] for n in HISTORY}

    def report(self, root: Path, key: str, baseline: int) -> dict[str, object]:
        panels = {n: self.panel(n) for n in ("main", "alt", "legacy", "legacyalt")}
        history = self.history()
        merged = combine(history)
        check_history(merged)
        pair = {p: paired(panels["main"][p], panels["alt"][p]) for p in LABELS}
        official = json.loads((self.path / "official.json").read_text())
        live = json.loads((self.path / "live.json").read_text())
        transfer = json.loads((self.path / "transfer.json").read_text())
        total = official["run"]["audit"]["tokens"]
        equal = live["identical"] and official["repeat"]["identical"]
        decision = gate(
            counts(panels["main"]),
            counts(panels["alt"]),
            {p: v["both"] for p, v in pair.items()},
            counts(merged),
            total,
            equal,
        )
        more = {p: transfer["summary"][p]["correct"] for p in LABELS}
        transfer["reduced"] = transfer["audit"]["drift"]["prompts"]
        decision["confirmed"] = integrity(decision, more)
        return {
            "policy": json.loads((root / (key + "choice.json")).read_text())["mode"],
            "gate": decision,
            "pair": pair,
            "official": official,
            "public_savings": savings(baseline, total),
            "live": live,
            "transfer": transfer,
            "history": stats(merged),
            "without_dev16": stats(combine({n: g for n, g in history.items() if n != "prev16"})),
            "older": {k: {p: summary(v[p]) for p in LABELS} for k, v in history.items()},
            "effects": {k: transition(g) for k, g in {**panels, "history": merged}.items()},
            **{name: self.load(name) for name in panels},
        }


def write_rows(root: Path, out: Path) -> None:
    with (out / "changes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "version",
                "panel",
                "row",
                "group",
                "type",
                "17s",
                "18a",
                "trial",
                "tokens_before",
                "tokens_after",
                "error_class",
            ]
        )
        for key, label in zip(KEYS, NAMES, strict=True):
            ds = DatasetReport(root / (key + "checks"))
            groups = {n: ds.panel(n) for n in ("main", "alt", "legacy", "legacyalt")}
            for name, panel in {**groups, **ds.history()}.items():
                for i, (x, y, z) in enumerate(zip(*(panel[p] for p in LABELS), strict=True)):
                    if y.tokens != z.tokens or not z.correct:
                        writer.writerow(
                            [
                                label,
                                name,
                                i + 1,
                                z.topic,
                                z.kind,
                                int(x.correct),
                                int(y.correct),
                                int(z.correct),
                                y.tokens,
                                z.tokens,
                                z.outcome,
                            ]
                        )


def baseline_group(value: object, p: str) -> object:
    if not isinstance(value, dict):
        raise TypeError("Invalid summary type")
    if "summary" not in value:
        raise ValueError("Invalid summary")
    return value["summary"][p]


def publish(root: Path) -> None:
    out = root / "p19results"
    out.mkdir(exist_ok=True)
    controls = {
        p: audit(root.parent / "data/Test.csv", root / k)
        for p, k in (("17s", "p18public17s"), ("18a", "a18public"))
    }
    if controls["17s"] != controls["18a"]:
        raise ValueError("Different official controls")
    baseline = int(controls["18a"]["tokens"])
    info = {
        name: DatasetReport(root / (key + "checks")).report(root, key, baseline)
        for key, name in zip(KEYS, NAMES, strict=True)
    }
    for k in ("main", "alt", "legacy", "legacyalt", "transfer", "history"):
        for p in LABELS[:2]:
            if (
                len({json.dumps(baseline_group(v[k], p), sort_keys=True) for v in info.values()})
                != 1
            ):
                raise ValueError("Inconsistent controls")
    obj = {
        "controls": controls,
        "candidates": info,
        "rotation": json.loads((root / "p19rotation.json").read_text()),
    }
    write_rows(root, out)
    (out / "study.json").write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    for label, v in info.items():
        print(label, v["gate"], v["effects"], v["public_savings"], flush=True)


if __name__ == "__main__":
    publish(Path("../runs"))

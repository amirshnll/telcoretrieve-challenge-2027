import json
from dataclasses import dataclass
from pathlib import Path

from telco.audit15 import rows
from telco.audit20 import LABELS, combined, counts, paired
from telco.phase19 import HISTORY
from telco.run20 import gate
from telco.study19 import summary as describe
from telco.validation import Result, compare
from telco.verify19 import compare_groups

BASE = LABELS[:3]
NEW = LABELS[3:]
PREFIX = dict(zip(NEW, ("p20", "b20", "c20"), strict=True))
Panel = dict[str, list[Result]]


def validate(panel: Panel, n: int) -> None:
    if set(panel) != set(LABELS) or n < 1 or len(panel["18a"]) != n:
        raise ValueError("Missing groups")
    for items in panel.values():
        compare(panel["18a"], items)


def summary(panel: Panel) -> dict[str, dict[str, object]]:
    return {p: describe(items) for p, items in panel.items()}


def slice_panel(panel: Panel, mask: list[bool]) -> Panel:
    if not any(mask):
        raise ValueError("Empty group")
    return {p: [x for x, m in zip(group, mask, strict=True) if m] for p, group in panel.items()}


def distribute(panel: Panel, tags: list[str]) -> dict[str, dict[str, dict[str, object]]]:
    return {key: summary(slice_panel(panel, [v == key for v in tags])) for key in sorted(set(tags))}


def subset(panel: Panel, kind: str) -> Panel:
    return slice_panel(panel, [r.kind == kind for r in panel["18a"]])


def differences(panel: Panel) -> dict[str, dict[str, dict[str, object]]]:
    return {p: {b: compare_groups(panel[b], panel[p]) for b in BASE} for p in NEW}


def report(panel: Panel, detailed: bool) -> dict[str, object]:
    data: dict[str, object] = {
        "summary": summary(panel),
        "formats": distribute(panel, [x.kind for x in panel["18a"]]),
    }
    if detailed:
        tf = subset(panel, "tf")
        data.update(
            changes=differences(panel),
            tf_changes=differences(tf),
            truth=distribute(tf, [r.truth for r in tf["18a"]]),
            topic=distribute(tf, [r.topic for r in tf["18a"]]),
        )
    return data


def grade_release(
    label: str,
    tokens: int,
    repeat: bool,
    main: Panel,
    stress: Panel,
    orders: dict[str, dict[str, int]],
    confirmation: Panel,
) -> dict[str, object]:
    if label not in NEW:
        raise ValueError("Not a candidate")

    def delta(panel: Panel, tf: bool = False) -> int:
        scores = {p: counts(g)["tf"] if tf else sum(x.correct for x in g) for p, g in panel.items()}
        return scores[label] - max(scores[b] for b in BASE)

    def drift(metric: str) -> int:
        return orders[label][metric] - max(orders[b][metric] for b in BASE)

    tf, first, primary, hard = delta(main, True), drift("first"), delta(main), delta(stress)
    passed = gate(tokens, tf, first, primary, hard, repeat)
    return {
        "passed": passed,
        "tf_delta": tf,
        "first_delta": first,
        "primary_delta": primary,
        "stress_delta": hard,
        "cyclic_delta": drift("same"),
        "invariant_delta": drift("all"),
        "confirmation_delta": delta(confirmation),
        "confirmed": passed
        and drift("same") > 0
        and drift("all") >= 0
        and delta(confirmation) >= 0
        and delta(confirmation, True) >= 0,
    }


@dataclass(frozen=True)
class Archive:
    root: Path

    def panel(self, key: str) -> Panel:
        panel: Panel = {}
        for name, prefix in PREFIX.items():
            obj = json.loads((self.root / (prefix + "checks") / (key + ".json")).read_text())
            new = {k: [Result(**x) for x in v] for k, v in obj["rows"].items()}
            if set(new) != {*BASE, name}:
                raise ValueError("Unexpected group")
            for k, v in new.items():
                if k in panel and panel[k] != v:
                    raise ValueError("Mismatched controls")
                panel[k] = v
        validate(panel, len(panel["18a"]))
        return panel

    def history(self) -> dict[str, Panel]:
        parts = {key: self.panel(key) for key in HISTORY if key != "prev10"}
        parts["prev10"] = merge({key: self.panel(key) for key in ("old120", "old80")})
        return {key: parts[key] for key in HISTORY}

    def pairs(self, main: Panel, stress: Panel) -> dict[str, dict[str, int]]:
        left = rows(self.root / "p20bank/primary")
        right = rows(self.root / "p20bank/stress")
        return {k: paired(left, right, main[k], stress[k]) for k in LABELS}


def merge(parts: dict[str, Panel]) -> Panel:
    return {label: combined({k: part[label] for k, part in parts.items()}) for label in LABELS}

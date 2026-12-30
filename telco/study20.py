import csv
import json
from collections.abc import Mapping
from pathlib import Path
from statistics import mean

from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.tokens import count_tokens

from telco.audit import audit
from telco.audit20 import LABELS
from telco.diagnose import Dataset
from telco.order20 import NAMES
from telco.phase19 import savings
from telco.phase20 import (
    NEW,
    PREFIX,
    Archive,
    Panel,
    distribute,
    grade_release,
    merge,
    report,
    summary,
    validate,
)
from telco.reconcile import Snapshot
from telco.twenty import BASIC
from telco.validation import Result
from telco.verify19 import alignment, context


def costs(qs: list[ChallengeQuestion], snap: list[Snapshot], total: int) -> dict[str, int | float]:
    lengths = []
    body = []
    tf: list[int] = []
    mc: list[int] = []
    for q, s in zip(qs, snap, strict=True):
        if q.id != s.key:
            raise ValueError("Invalid id")
        n = count_tokens(s.prompt)
        lengths.append(n)
        body.append(count_tokens(context(q, s.prompt)))
        (mc if q.options else tf).append(n)
    if sum(lengths) != total or not mc or not tf:
        raise ValueError("Incomplete audit")
    return {
        "mean": mean(lengths),
        "mc": mean(mc),
        "tf": mean(tf),
        "max": max(lengths),
        "body": mean(body),
        "over100": sum(n > 100 for n in lengths),
    }


def history_ok(info: Mapping[str, Mapping[str, object]]) -> None:
    check = {"18a": 1635, "19b": 1629, "19c": 1633}
    if set(info) != set(LABELS) or any(info[k]["correct"] != n for k, n in check.items()):
        raise ValueError("Historical control mismatch")


def check_controls(panel: Panel) -> None:
    validate(panel, 200)
    if [sum(x.correct for x in panel[k]) for k in ("18a", "19b", "19c")] != [185, 183, 183]:
        raise ValueError("Invalid primary controls")


def blind(panel: Panel) -> dict[str, object]:
    validate(panel, 200)
    if any(sum(r.kind == t for r in panel["18a"]) != 100 for t in ("mc", "tf")):
        raise ValueError("Unexpected group size")
    return report(panel, True)


def tags(folder: Path) -> list[str]:
    return [
        "basic" if json.loads(line)["route"] in BASIC else "specialized"
        for line in (folder / "routes.jsonl").read_text().splitlines()
    ]


def official(root: Path) -> dict[str, dict[str, object]]:
    data = Dataset.load(root.parent / "data/Test.csv")
    if data.labels or len(data.questions) != 100:
        raise ValueError("Invalid source")
    control = Snapshot.load(root / NAMES["18a"])
    start = sum(count_tokens(x.prompt) for x in control)
    result: dict[str, dict[str, object]] = {}
    for label, folder in NAMES.items():
        path = root / folder
        rows = Snapshot.load(path)
        checked = audit(data.source, path)
        total = int(checked["tokens"])
        stats = json.loads((path / "metrics.json").read_text())
        if stats["accuracy"] is not None:
            raise ValueError("Unexpected official accuracy")
        info = costs(data.questions, rows, total)
        differences = {}
        for kind, is_mc in (("mc", True), ("tf", False)):
            pairs = [
                (x, y)
                for x, y, q in zip(control, rows, data.questions, strict=True)
                if bool(q.options) == is_mc
            ]
            differences[kind] = {
                "prompts": sum(x.prompt != y.prompt for x, y in pairs),
                "answers": sum(x.answer != y.answer for x, y in pairs),
            }
        result[label] = {
            "costs": info,
            "audit": checked,
            "change": alignment(control, rows),
            "saving": savings(start, total),
            "types": differences,
            "seconds": stats["seconds"],
        }
    return result


def detail(out: Path, panels: dict[str, Panel]) -> None:
    with (out / "changes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "panel",
                "row",
                "kind",
                "topic",
                *LABELS,
                *[p + "_tokens" for p in LABELS],
                *[p + "_outcome" for p in NEW],
            ]
        )
        for name, p in panels.items():
            for i, group in enumerate(zip(*(p[k] for k in LABELS), strict=True)):
                x = group[0]
                writer.writerow(
                    [
                        name,
                        i + 1,
                        x.kind,
                        x.topic,
                        *[int(v.correct) for v in group],
                        *[v.tokens for v in group],
                        *[v.outcome for v in group[3:]],
                    ]
                )


def publish(root: Path) -> None:
    out = root / "p20results"
    out.mkdir(exist_ok=True)
    data = Archive(root)
    panels = {
        k: data.panel(k)
        for k in ("primary", "stress", "main", "alt", "legacy", "legacyalt", "transfer")
    }
    primary, stress = panels["primary"], panels["stress"]
    check_controls(primary)
    histories = data.history()
    previous = merge(histories)
    validate(previous, 1820)
    history_ok(summary(previous))
    verified = json.loads((root / "p20verified.json").read_text())
    final = {k: [Result(**x) for x in group] for k, group in verified["rows"].items()}
    market = official(root)
    orders = {k: json.loads((root / ("p20order" + k) / "report.json").read_text()) for k in LABELS}
    if any(x["pairs"] != 155 or x["n"] != 50 for x in orders.values()):
        raise ValueError("Missing placements")
    audits = {
        k: {
            task: json.loads((root / (prefix + "checks") / (task + ".json")).read_text())
            for task in ("official", "fresh")
        }
        for k, prefix in PREFIX.items()
    }
    release = {}
    for k in NEW:
        repeat = all(item["identical"] for item in audits[k].values())
        tokens = audits[k]["official"]["audit"]["tokens"]
        release[k] = grade_release(k, tokens, repeat, primary, stress, orders, final)
        print(k, release[k], flush=True)
    grouped = {k: blind(v) for k, v in panels.items()}
    grouped["confirmation"] = blind(final)
    grouped["history"] = report(previous, True)
    versions = {k: summary(v) for k, v in histories.items()}
    routes = tags(root / "a18public")
    comparison = {
        "official": market,
        "rotation": orders,
        "validation": grouped,
        "versions": versions,
        "pair": data.pairs(primary, stress),
        "release": release,
        "audits": audits,
        "confirmation_groups": distribute(final, verified["cohort"]),
        "path_mix": {
            "official_basic": routes.count("basic"),
            "primary": distribute(primary, tags(root / "p20primary18a")),
            "confirmation": distribute(final, tags(root / "p20final18a")),
        },
        "confirmation_audit": verified["audit"],
    }
    detail(out, {**panels, "confirmation": final, **histories})
    (out / "study.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    publish(Path("../runs"))

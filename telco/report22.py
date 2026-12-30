import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import permutations
from pathlib import Path

from matplotlib import pyplot as plt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.audit import audit
from telco.audit15 import rows
from telco.blend22 import selected as frozen
from telco.bound22 import eligible
from telco.cycle20 import load
from telco.diagnose import Dataset
from telco.language14 import profile
from telco.logic22 import strand
from telco.mapping21 import protected
from telco.order20 import stability, variations
from telco.reconcile import Snapshot
from telco.report21 import paths
from telco.review import review
from telco.run21 import PANELS, alternate
from telco.run22 import source
from telco.runner import DATA
from telco.shift21 import distance, groups
from telco.study19 import summary, values
from telco.trial20 import unpack
from telco.trial21 import ROOT, locked
from telco.validation import Result, compare, intervals
from telco.verify16 import drift_counts
from telco.verify19 import hits

OUT = Path("benchmarks/phase22")
NAMES = ("18a", "20c", "21", "22")


@dataclass(frozen=True)
class Gate:
    cost: int
    rotated: int
    reverse: int
    repeat: bool
    drift: int
    old: tuple[int, ...]
    new: int

    def passed(self) -> bool:
        return (
            0 < self.cost < 10000
            and self.rotated == 155
            and self.reverse == 50
            and self.repeat
            and self.drift == 0
            and len(self.old) == 5
            and min(self.old) >= 0
            and self.new > 0
        )


def common(before: list[list[bool]], new: list[bool]) -> dict[str, int]:
    if len(before) != 3 or not new:
        raise ValueError("Invalid controls")
    shared = fixed = 0
    for a, b, c, d in zip(*before, new, strict=True):
        if not (a or b or c):
            shared += 1
            fixed += int(d)
    return {"shared": shared, "fixed": fixed, "remaining": shared - fixed}


def pair_counts(pairs: list[tuple[str, bool]]) -> int:
    bins: dict[str, list[bool]] = defaultdict(list)
    for k, t in pairs:
        bins[k].append(t)
    if not bins or any(len(v) != 2 for v in bins.values()):
        raise ValueError("Invalid pairs")
    return sum(all(v) for v in bins.values())


def save(key: str, obj: object) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / (key + ".json")).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def exhaustive() -> dict[str, int]:
    qs, base = load(ROOT, "p22official", Dataset.load(DATA / "Test.csv"))
    count = drift = guarded = 0
    policy = frozen()
    for q, x in zip(qs, base, strict=True):
        if protected(q):
            guarded += 1
            continue
        evidence = hits(x)
        for perm in permutations(q.options.values()):
            r = Question(q.id, q.question, dict(zip(q.options, perm, strict=True)))
            layout, prompt = policy.prepare(r, evidence, 4096)
            if any(r.options[layout.decode(k)] != v for k, v in layout.question.options.items()):
                raise ValueError("Invalid mapping")
            count += 1
            drift += int(prompt.input_prompt != x.prompt)
    info = {"layouts": count, "drift": drift, "guarded": guarded}
    if count != 2460 or guarded:
        raise ValueError("Incomplete coverage")
    save("permutations", info)
    print(info)
    return info


def verify_cost(root: Path, mode: str, cost: int) -> None:
    expected = json.loads((root / "p22selected.json").read_text())
    costs = [x["cost"] for x in expected["trials"] if x["mode"] == mode]
    if expected["mode"] != mode or costs != [cost]:
        raise ValueError("Public cost drift")


def public() -> tuple[int, int, int, bool]:
    data = Dataset.load(DATA / "Test.csv")
    if len(data.questions) != 100 or data.labels:
        raise ValueError("Invalid public sample")
    first, second = ROOT / "p22official", ROOT / "p22repeat"
    for src in (first, second):
        frozen().verify(data.source, src)
    repeat = Snapshot.load(first) == Snapshot.load(second) and all(
        (first / p).read_bytes() == (second / p).read_bytes()
        for p in ("submission.csv", "model.jsonl", "mapping.jsonl")
    )
    cost = int(audit(data.source, first)["tokens"])
    verify_cost(ROOT, frozen().mode, cost)
    qs, base = load(ROOT, "p22official", data)
    rot = Dataset.load(ROOT / "p19rotation/rotated.csv").questions
    folder = ROOT / "p22cycle"
    panels = []
    for i, group in enumerate(variations(qs, rot)):
        path = folder / f"set{i}.csv"
        if Dataset.load(path).questions != group:
            raise ValueError("Unexpected permutation")
        frozen().verify(path, folder / str(i))
        panels.append((group, Snapshot.load(folder / str(i))))
    order = stability(qs, base, panels)
    rev = ROOT / "p21reverse.csv"
    changed = Dataset.load(rev).questions
    if changed != [alternate(q) for q in qs]:
        raise ValueError("Reverse drift")
    frozen().verify(rev, ROOT / "p22reverse")
    snapshot = Snapshot.load(ROOT / "p22reverse")
    same = sum(
        unpack(q, x) == unpack(r, y) for q, x, r, y in zip(qs, base, changed, snapshot, strict=True)
    )
    notes = {}
    for label, src in paths("official").items():
        audit(data.source, src)
        notes[label] = drift_counts(Snapshot.load(src), Snapshot.load(first))
    info = {
        "cost": cost,
        "cyclic": order,
        "reverse": same,
        "repeat": repeat,
        "audit": audit(data.source, first),
        "changes": notes,
        "reversed": drift_counts(base, snapshot),
    }
    print("official", info, flush=True)
    save("official", info)
    return cost, order["same"], same, repeat


def panels(key: str) -> tuple[Dataset, dict[str, Path]]:
    if key in ("blind", "logic", "dev"):
        bank = "p22logicbank" if key == "logic" else "p22bank/" + key
        folders = {s: ROOT / ("p22" + key + s) for s in NAMES[:-1]}
        folders["22"] = ROOT / ("p22trial" + frozen().mode if key == "dev" else "p22" + key)
    else:
        bank = source(key)[0]
        folders = {**paths(key), "22": ROOT / ("p22" + key)}
    return Dataset.load(ROOT / bank), folders


def full(key: str) -> dict[str, list[Result]]:
    data, folders = panels(key)
    bank = data.source.parent
    locked().verify(data.source, folders["21"])
    frozen().verify(data.source, folders["22"])
    if len(data.labels) != {"dev": 100, "logic": 60}.get(key, 200):
        raise ValueError("Invalid sample")
    base = Snapshot.load(folders["21"])
    table = {}
    facts = [x.fact for x in rows(bank)]
    for name, p in folders.items():
        audit(data.source, p)
        if not (p / "score.json").is_file():
            review(bank, p)
        table[name] = values(data, p)
        for a, b in zip(base, Snapshot.load(p), strict=True):
            if a.key != b.key or a.ids != b.ids[: len(a.ids)] or a.texts != b.texts[: len(a.texts)]:
                raise ValueError("Changed original evidence")
    info = {}
    for name, group in table.items():
        change = compare(group, table["22"])
        stats = {
            **summary(group),
            "split": {
                k: summary([x for x in group if x.kind == k])
                for k in sorted({x.kind for x in group})
            },
            "topics": {
                k: summary([x for x in group if x.topic == k])
                for k in sorted({x.topic for x in group})
            },
            "to22": {
                "gained": change.gained,
                "lost": change.lost,
                "p": change.p_exact,
                "ci95": intervals(group, table["22"]),
            },
        }
        if key in ("dev", "blind"):
            clean = [x for f, x in zip(facts, group, strict=True) if eligible(f.kind, f.value)]
            stats["filtered"] = summary(clean)
        if key == "logic":
            stats["paired"] = {
                k: pair_counts(
                    [
                        (f.doc, x.correct)
                        for f, x in zip(facts, group, strict=True)
                        if strand(f.evidence) == k
                    ]
                )
                for k in ("condition", "exception", "prohibition")
            }
        info[name] = stats
        print(
            key,
            name,
            change.old.correct,
            change.old.n,
            "mean",
            change.old.tokens / change.old.n,
            "score",
            round(change.old.score, 4),
            "TF",
            sum(x.kind == "tf" and x.correct for x in group),
            "MC",
            sum(x.kind == "mc" and x.correct for x in group),
            flush=True,
        )
    save(key, info)
    return table


def contrast(key: str, group: dict[str, list[Result]]) -> dict[str, object]:
    data, folders = panels(key)
    before = Snapshot.load(folders["21"])
    after = Snapshot.load(folders["22"])
    prior = [[x.correct for x in group[s]] for s in NAMES[:-1]]
    common_errors = common(prior, [x.correct for x in group["22"]])
    failures: Counter[str] = Counter()
    for a, b, c, d in zip(*(group[s] for s in NAMES), strict=True):
        if not any((a.correct, b.correct, c.correct)):
            failures[(c.outcome if not d.correct else "fixed")] += 1
    official = Dataset.load(DATA / "Test.csv").questions
    return {
        "shared": common_errors,
        "outcomes21": dict(failures),
        "profile": profile(data.questions),
        "intent_tv": distance(groups(official), groups(data.questions)),
        "drift": drift_counts(before, after),
    }


def chart(results: dict[str, dict[str, list[Result]]]) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    for j, (label, color) in enumerate(
        zip(NAMES, ("#42566e", "#b56b38", "#84a99d", "#006860"), strict=True)
    ):
        heights = [
            100 * sum(x.correct for x in group[label]) / len(group[label])
            for group in results.values()
        ]
        bars = ax.bar(
            [i + (j - 1.5) * 0.22 for i in range(len(results))],
            heights,
            width=0.21,
            color=color,
            label=label,
        )
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
    ax.set_xticks(range(len(results)), [k.title() for k in results])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Rel-19 synthetic evaluation   /   Paired variants share facts", loc="left")
    ax.legend(ncol=4, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "accuracy.png", dpi=150)
    plt.close(fig)


def report() -> None:
    fresh = rows(ROOT / "p22bank/blind")
    practice = rows(ROOT / "p22bank/dev")
    if {a.fact.family for a in fresh} & {b.fact.family for b in practice}:
        raise ValueError("Shared families")
    cost, rotated, reverse, repeat = public()
    layouts = json.loads((OUT / "permutations.json").read_text())
    if layouts["layouts"] != 2460 or layouts["guarded"]:
        raise ValueError("Incomplete layout test")
    data = {k: full(k) for k in ("dev", *PANELS[1:], "blind", "logic")}
    diagnostics = {k: contrast(k, g) for k, g in data.items()}
    save("diagnostics", diagnostics)
    chart({k: g for k, g in data.items() if k != "dev"})
    for label in NAMES[:-1]:
        deltas = {
            k: sum(x.correct for x in g["22"]) - sum(x.correct for x in g[label])
            for k, g in data.items()
        }
        gate = Gate(
            cost,
            rotated,
            reverse,
            repeat,
            layouts["drift"],
            tuple(deltas[k] for k in PANELS[1:]),
            deltas["blind"],
        )
        print(label, deltas, gate.passed(), flush=True)
        save("gate_" + label, {**asdict(gate), "passed": gate.passed(), "deltas": deltas})
    readings: list[dict[str, float]] = []
    for p in ROOT.glob("p22*/**/hardware.jsonl"):
        readings.extend(json.loads(line) for line in p.read_text().splitlines())
    peaks = {k: max(x[k] for x in readings if k in x) for k in readings[0] if k != "seconds"}
    save("hardware", {"samples": len(readings), "peak": peaks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["layouts", "report"])
    task = parser.parse_args().task
    if task == "layouts":
        exhaustive()
    else:
        report()

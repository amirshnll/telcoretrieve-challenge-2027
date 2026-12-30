import json
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import permutations
from pathlib import Path

from matplotlib import pyplot as plt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.audit import audit
from telco.audit15 import rows
from telco.cycle20 import accuracy, load
from telco.diagnose import Dataset
from telco.mapping21 import protected
from telco.order20 import stability, variations
from telco.reconcile import Snapshot
from telco.review import review
from telco.run21 import PANELS, alternate, match_panel, sources
from telco.runner import DATA
from telco.study19 import summary, values
from telco.trial20 import unpack
from telco.trial21 import ROOT, locked
from telco.validation import Result, compare, intervals
from telco.verify16 import drift_counts
from telco.verify19 import alignment, hits

LABELS = ("18a", "20c", "21")
OUT = Path("benchmarks/phase21")


@dataclass(frozen=True)
class Gate:
    tokens: int
    cyclic: int
    reverse: int
    repeat: bool
    gains: tuple[int, ...]

    def passed(self) -> bool:
        return (
            0 < self.tokens < 10000
            and self.cyclic == 155
            and self.reverse == 50
            and self.repeat
            and len(self.gains) == 5
            and min(self.gains) >= 0
        )


@dataclass(frozen=True)
class Pairing:
    n: int
    both: int
    gained: int
    lost: int
    neither: int


def aggregate(old: list[bool], new: list[bool]) -> Pairing:
    if not old:
        raise ValueError("Empty sample")
    counts = Counter(zip(old, new, strict=True))
    return Pairing(
        len(old), counts[True, True], counts[False, True], counts[True, False], counts[False, False]
    )


def paths(name: str) -> dict[str, Path]:
    _, ref, previous = sources(name)
    return {"18a": ROOT / ref, "20c": ROOT / previous, "21": ROOT / ("p21" + name)}


def save(key: str, info: object) -> None:
    (OUT / (key + ".json")).write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


def exhaustive() -> dict[str, int]:
    data = Dataset.load(DATA / "Test.csv")
    qs, base = load(ROOT, "p21official", data)
    strategy = locked()
    n = guarded = different = 0
    for q, x in zip(qs, base, strict=True):
        if protected(q):
            guarded += 1
            continue
        evidence = hits(x)
        for perm in permutations(q.options.values()):
            r = Question(q.id, q.question, dict(zip(q.options, perm, strict=True)))
            layout, prompt = strategy.prepare(r, evidence, 4096)
            for letter, text in layout.question.options.items():
                if r.options[layout.decode(letter)] != text:
                    raise ValueError("Invalid remapping")
            n += 1
            different += int(prompt.input_prompt != x.prompt)
    return {"layouts": n, "different_prompts": different, "guarded": guarded}


def cyclic(name: str) -> dict[str, int]:
    data = Dataset.load(ROOT / sources(name)[0])
    initial, base = load(ROOT, "p21" + name, data)
    folder = ROOT / ("p21cycle" + name)
    path = ROOT / ("p19rotation/rotated.csv" if name == "official" else "p20bank/stress")
    first = [q for q in Dataset.load(path).questions if q.options]
    if name == "primary":
        first = match_panel(initial, first)
    panels = []
    for i, group in enumerate(variations(initial, first)):
        source = folder / f"set{i}.csv"
        if Dataset.load(source).questions != group:
            raise ValueError("Invalid shifts")
        locked().verify(source, folder / str(i))
        panels.append((group, Snapshot.load(folder / str(i))))
    info = stability(initial, base, panels)
    report = json.loads((folder / "report.json").read_text())
    if report != (info if not data.labels else accuracy([(initial, base), *panels], data.labels)):
        raise ValueError("Rotation audit failed")
    return info


def public() -> tuple[int, int, int, bool]:
    data = Dataset.load(DATA / "Test.csv")
    if len(data.questions) != 100 or data.labels:
        raise ValueError("Expected unlabelled input")
    first = ROOT / "p21official"
    second = ROOT / "p21repeat"
    for folder in (first, second):
        locked().verify(data.source, folder)
    repeat = all(
        (first / f).read_bytes() == (second / f).read_bytes()
        for f in ("submission.csv", "mapping.jsonl", "model.jsonl")
    ) and Snapshot.load(first) == Snapshot.load(second)
    order = cyclic("official")
    cyclic("primary")
    rev = ROOT / "p21reverse.csv"
    locked().verify(rev, ROOT / "p21reverse")
    changed = Dataset.load(rev).questions
    table = {}
    reverse_same = 0
    total = 0
    for label, src in paths("official").items():
        checked = audit(data.source, src)
        qs, base = load(ROOT, src.name, data)
        if changed != [alternate(q) for q in qs] or len(qs) != 50:
            raise ValueError("Reverse input drift")
        target = ROOT / ("p21reverse" + ("" if label == "21" else label))
        audit(rev, target)
        rotated = Snapshot.load(target)
        same = sum(
            unpack(q, x) == unpack(r, y)
            for q, x, r, y in zip(qs, base, changed, rotated, strict=True)
        )
        drift = drift_counts(base, rotated)
        if label == "21":
            reverse_same = same
            total = int(checked["tokens"])
        before = ROOT / ("p20order" + label) / "report.json"
        table[label] = {
            "audit": checked,
            "mean": int(checked["tokens"]) / 100,
            "cyclic": order if label == "21" else json.loads(before.read_text()),
            "reverse_same": same,
            "reverse_drift": drift,
            "vs21": alignment(Snapshot.load(src), Snapshot.load(first)),
        }
        print("public", label, table[label], flush=True)
    save("public", table)
    return total, order["same"], reverse_same, repeat


def panel(name: str) -> dict[str, list[Result]]:
    bank = ROOT / sources(name)[0]
    data = Dataset.load(bank)
    folders = paths(name)
    locked().verify(data.source, folders["21"])
    if not (folders["21"] / "score.json").exists():
        review(bank, folders["21"])
    group = {}
    base = Snapshot.load(folders["18a"])
    for label, src in folders.items():
        audit(data.source, src)
        alignment(base, Snapshot.load(src))
        group[label] = values(data, src)
        if len(group[label]) != 200:
            raise ValueError("Incomplete panel")
    info = {}
    for label, results in group.items():
        change = compare(results, group["21"])
        split = {k: summary([x for x in results if x.kind == k]) for k in ("tf", "mc")}
        info[label] = {
            **summary(results),
            **split,
            "topics": {
                k: summary([x for x in results if x.topic == k])
                for k in sorted({x.topic for x in results})
            },
            "vs21": {
                "gained": change.gained,
                "lost": change.lost,
                "p": change.p_exact,
                "ci95": intervals(results, group["21"]),
            },
        }
        print(
            name,
            label,
            sum(x.correct for x in results),
            "TF",
            split["tf"]["correct"],
            "MC",
            split["mc"]["correct"],
            "mean",
            summary(results)["mean_tokens"],
            "score",
            change.old.score,
            "gained",
            change.gained,
            "lost",
            change.lost,
            flush=True,
        )
    save(name, info)
    return group


def wording(a: dict[str, list[Result]], b: dict[str, list[Result]]) -> None:
    for x, y in zip(rows(ROOT / "p21bank/transfer"), rows(ROOT / "p21bank/rewrite"), strict=True):
        if (x.fact, x.options, x.answer) != (
            y.fact,
            y.options,
            y.answer,
        ) or x.question == y.question:
            raise ValueError("Not a matched rewrite")
    info = {}
    for label in LABELS:
        left, right = a[label], b[label]
        compare(left, right)
        pair = aggregate([x.correct for x in left], [y.correct for y in right])
        info[label] = {
            **asdict(pair),
            "unchanged": sum(x.answer == y.answer for x, y in zip(left, right, strict=True)),
        }
    save("wording", info)
    print("wording", info)


def chart(panels: dict[str, dict[str, list[Result]]]) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    for j, (label, color) in enumerate(zip(LABELS, ("#54647b", "#ed9e4b", "#047968"), strict=True)):
        heights = [sum(x.correct for x in group[label]) / 2 for group in panels.values()]
        bars = ax.bar(
            [i + (j - 1) * 0.26 for i in range(len(panels))],
            heights,
            width=0.25,
            label=label,
            color=color,
        )
        ax.bar_label(bars, fmt="%.1f", fontsize=9, padding=3)
    ax.set_xticks(range(len(panels)), [s.title() for s in panels])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Rel-19 synthetic panels   /   200 items per panel", loc="left")
    ax.legend(ncol=3, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "accuracy.png", dpi=160)
    plt.close(fig)


def hardware() -> None:
    readings: list[dict[str, float]] = []
    for path in ROOT.glob("p21*/**/hardware.jsonl"):
        readings.extend(json.loads(line) for line in path.read_text().splitlines())
    if not readings:
        raise ValueError("Missing monitor samples")
    limits = {k: max(x[k] for x in readings if k in x) for k in readings[0] if k != "seconds"}
    save("hardware", {"samples": len(readings), "peak": limits})


def report() -> None:
    OUT.mkdir(exist_ok=True)
    total, same, reverse_same, repeat = public()
    tests = exhaustive()
    print("permutations", tests)
    save("permutations", tests)
    groups = {name: panel(name) for name in PANELS[1:]}
    wording(groups["transfer"], groups["rewrite"])
    chart(groups)
    hardware()
    for ref in LABELS[:2]:
        gains = tuple(
            sum(x.correct for x in group["21"]) - sum(y.correct for y in group[ref])
            for group in groups.values()
        )
        gate = Gate(total, same, reverse_same, repeat, gains)
        info = {**asdict(gate), "passed": gate.passed() and not tests["different_prompts"]}
        print(ref, info)
        save("gate_" + ref, info)


if __name__ == "__main__":
    report()

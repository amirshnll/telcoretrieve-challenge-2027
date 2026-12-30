import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from telco.audit import audit
from telco.audit17 import band, distance
from telco.candidate19 import Candidate, verify_choice
from telco.diagnose import Dataset
from telco.guard19 import policy
from telco.language14 import intent, parse
from telco.nineteen import Policy
from telco.phase18 import absolute
from telco.reconcile import Snapshot
from telco.reliability import records
from telco.reserve19 import Balanced, plan
from telco.runner15 import Run
from telco.runner19 import experiments
from telco.study19 import LABELS, Panel, release, summary
from telco.verify17 import ensure_equal
from telco.verify19 import alignment, inspect


def distances(a: list[str], b: list[str]) -> float:
    return distance(Counter(a), Counter(b))


def paired_profile(data: Panel, kinds: list[str]) -> dict[str, dict[str, dict[str, object]]]:
    return {
        k: {p: summary([x for x, t in zip(data[p], kinds, strict=True) if t == k]) for p in LABELS}
        for k in sorted(set(kinds))
    }


def parity(a: list[Snapshot], b: list[Snapshot], old: str, new: str) -> bool:
    ensure_equal(alignment(a, b), old, new)
    return True


def gate(
    main: dict[str, int],
    alt: dict[str, int],
    both: dict[str, int],
    history: dict[str, int],
    tokens: int,
    equal: bool,
) -> dict[str, object]:
    if any(set(g) != set(LABELS) for g in (main, alt, both, history)):
        raise ValueError("Missing comparisons")
    delta = [g["19"] - g[p] for g in (main, alt) for p in LABELS[:2]]
    robust = both["19"] - both["18a"]
    past = history["19"] - history["18a"]
    return {
        "passed": release(tokens, delta, robust, past, equal),
        "accuracy_differences": delta,
        "public_tokens": tokens,
        "both_delta": robust,
        "history_delta": past,
        "reproducible": equal,
    }


def choose_policy(root: Path, key: str) -> Policy:
    if key not in ("p19", "b19"):
        raise ValueError("Invalid run")
    meta = json.loads((root / (key + "choice.json")).read_text())
    mode = meta["mode"]
    if key == "p19":
        return policy(mode)
    return Balanced(verify_choice(mode, meta["screen"]))


def intents(data: Dataset) -> list[str]:
    return [intent(parse(q.question).stem, q.options) for q in data.questions]


@dataclass(frozen=True)
class Archive:
    root: Path
    prefix: str
    strategy: Policy

    def runs(self, name: str) -> list[Run]:
        fn = experiments if self.prefix == "p19" else plan
        return fn(name, self.strategy.mode)

    def verify(self, run: Run, data: Dataset, other: Path) -> dict[str, object]:
        info = inspect(self.root, run, data, self.strategy)
        before = audit(data.source, other)
        after = audit(data.source, self.root / run.name)
        key = "submission_sha256"
        info["identical"] = parity(
            Snapshot.load(other),
            Snapshot.load(self.root / run.name),
            str(before[key]),
            str(after[key]),
        )
        return info

    def official(self) -> dict[str, object]:
        run = self.runs("official")[0]
        data = Dataset.load(self.root.parent / "data/Test.csv")
        if data.labels or len(data.questions) != 100:
            raise ValueError("Unexpected official source")
        current = self.root / run.name
        info = inspect(self.root, run, data, self.strategy)
        trial = Snapshot.load(current)
        if json.loads((current / "metrics.json").read_text())["accuracy"] is not None:
            raise ValueError("Official accuracy must stay unknown")
        changes = {}
        before = Snapshot.load(self.root / "a18public")
        for p, k in (("17s", "p18public17s"), ("18a", "a18public")):
            audit(data.source, self.root / k)
            changes[p] = alignment(Snapshot.load(self.root / k), trial)
        drift: dict[str, Counter[str]] = {}
        for q, a, b, t in zip(data.questions, before, trial, intents(data), strict=True):
            for k in (t, "mc" if q.options else "tf"):
                s = drift.setdefault(k, Counter())
                s["n"] += 1
                s["prompts"] += int(a.prompt != b.prompt)
                s["answers"] += int(a.answer != b.answer)
        confidence = {}
        for name, path in (("18a", self.root / "a18public"), ("19", current)):
            obs = records(path)
            confidence[name] = sum(r.margin < 0.15 for r in obs)
        repeat = self.verify(self.runs("repeat")[0], data, current)
        return {
            "run": info,
            "drift": changes,
            "breakdown": drift,
            "narrow": confidence,
            "repeat": repeat,
        }

    def check(self, run: Run) -> dict[str, object]:
        panel, info = Candidate(self.root, self.strategy).check(run)
        if run.name[3:] in ("main", "alt"):
            folder = self.root / run.bank
            data = Dataset.load(folder)
            other = Dataset.load(self.root.parent / "data/Test.csv")
            tags = intents(data)
            prior = json.loads((folder / "prior.json").read_text())
            info["distribution"] = distances(tags, intents(other))
            info["intent"] = paired_profile(panel, tags)
            info["exposure"] = paired_profile(panel, [band(n) for n in prior])
            info["topic"] = paired_profile(panel, [x.topic for x in panel["19"]])
            info["accuracy95"] = {p: absolute(panel[p]) for p in LABELS}
        info["rows"] = {p: [asdict(x) for x in panel[p]] for p in LABELS}
        return info

    def save(self, name: str, obj: dict[str, object]) -> None:
        folder = self.root / (self.prefix + "checks")
        folder.mkdir(exist_ok=True)
        (folder / (name + ".json")).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
        print(name, "verified", flush=True)

    def process(self, name: str) -> None:
        if name == "official":
            self.save(name, self.official())
        elif name == "live":
            run = self.runs(name)[0]
            self.save(
                name,
                self.verify(
                    run, Dataset.load(self.root / run.bank), self.root / (self.prefix + "main")
                ),
            )
        else:
            for run in self.runs(name):
                self.save(run.name[3:], self.check(run))


if __name__ == "__main__":
    root = Path("../runs")
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix")
    parser.add_argument("tasks", nargs="+")
    args = parser.parse_args()
    archive = Archive(root, args.prefix, choose_policy(root, args.prefix))
    for task in args.tasks:
        archive.process(task)

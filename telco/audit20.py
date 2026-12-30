import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from telco.audit import audit
from telco.audit19 import parity
from telco.bank20 import check_pair
from telco.challenger20 import locked as other
from telco.challenger20 import runs
from telco.diagnose import Dataset
from telco.guard20 import Guard
from telco.order20 import NAMES
from telco.reconcile import Snapshot
from telco.run20 import locked, plan
from telco.runner15 import Run
from telco.study19 import values
from telco.support20 import Support, prepare, selection
from telco.synthesis import Item
from telco.twenty import Policy
from telco.validation import Result
from telco.verify19 import alignment, inspect

LABELS = tuple(NAMES)


def folders(job: Run) -> list[str]:
    code = job.name[3:]
    if code in ("primary", "stress"):
        return ["p20" + code + t for t in LABELS[:3]] + ["p20" + code, "b20" + code, "c20" + code]
    return [job.old] + [k + code for k in ("b19", "c19", "p20", "b20", "c20")]


def counts(group: list[Result]) -> dict[str, int]:
    return {k: sum(x.correct for x in group if x.kind == k) for k in ("tf", "mc")}


def combined(groups: dict[str, list[Result]]) -> list[Result]:
    if not groups or not all(groups.values()):
        raise ValueError("Missing groups")
    return [replace(x, key=name + "-" + x.key) for name, part in groups.items() for x in part]


def paired(left: list[Item], right: list[Item], a: list[Result], b: list[Result]) -> dict[str, int]:
    out = dict.fromkeys(("mc_same", "mc_both", "tf_flip", "tf_both", "mc", "tf"), 0)
    for x, y, u, v in zip(left, right, a, b, strict=True):
        check_pair(x, y)
        kind = "mc" if x.options else "tf"
        if (u.truth, v.truth, u.kind, v.kind, u.key) != (x.answer, y.answer, kind, kind, v.key):
            raise ValueError("Results misaligned")
        out[kind] += 1
        out[kind + "_both"] += int(u.correct and v.correct)
        if x.options:
            out["mc_same"] += int(x.options[u.answer] == y.options[v.answer])
        else:
            out["tf_flip"] += int(u.answer != v.answer)
    return out


@dataclass(frozen=True)
class Archive:
    root: Path
    prefix: str
    strategy: Guard | Policy
    tokens: int

    def jobs(self, k: str) -> list[Run]:
        if self.prefix == "c20":
            return prepare(k, self.strategy.mode)
        fn = plan if self.prefix == "p20" else runs
        return fn(k, self.strategy.mode)

    def verify(self, k: str) -> dict[str, object]:
        job = self.jobs(k)[0]
        data = Dataset.load(
            self.root / job.bank if job.bank else self.root.parent / "data/Test.csv"
        )
        result = inspect(self.root, job, data, self.strategy)
        main = self.root / job.name
        a = audit(data.source, main)
        if k == "official":
            if a["tokens"] != self.tokens or data.labels or a["calls"] != 100:
                raise ValueError("Official drift")
            result["drift"] = {
                name: alignment(Snapshot.load(self.root / path), Snapshot.load(main))
                for name, path in list(NAMES.items())[:3]
            }
            repeat = self.jobs("repeat")[0]
            result["repeat"] = inspect(self.root, repeat, data, self.strategy)
            other_path = self.root / repeat.name
        elif k == "fresh":
            other_path = self.root / self.jobs("primary")[0].name
        else:
            raise ValueError("Invalid parity task")
        b = audit(data.source, other_path)
        result["identical"] = parity(
            Snapshot.load(main),
            Snapshot.load(other_path),
            str(a["submission_sha256"]),
            str(b["submission_sha256"]),
        )
        return result

    def panel(self, job: Run) -> dict[str, object]:
        data = Dataset.load(self.root / job.bank)
        result = inspect(self.root, job, data, self.strategy)
        main = Snapshot.load(self.root / job.name)
        parts = {}
        for label, name in zip(LABELS, folders(job), strict=True):
            if name != job.name and label in LABELS[3:]:
                continue
            base = self.root / name
            audit(data.source, base)
            alignment(Snapshot.load(base), main)
            group = values(data, base)
            parts[label] = [asdict(x) for x in group]
        return {"rows": parts, "run": result}

    def process(self, key: str) -> None:
        out = self.root / (self.prefix + "checks")
        out.mkdir(exist_ok=True)
        for job in self.jobs(key):
            k = job.name[3:]
            item = self.verify(key) if key in ("official", "fresh") else self.panel(job)
            (out / (k + ".json")).write_text(json.dumps(item, indent=2, allow_nan=False) + "\n")
            print(k, "verified", flush=True)


def view(root: Path, label: str) -> Archive:
    if label == "p20":
        choice = locked(root)
        return Archive(root, label, Policy(choice.mode), choice.tokens)
    if label == "b20":
        choice = other(root)
        return Archive(root, label, Guard(choice.mode), choice.tokens)
    if label == "c20":
        mode, tokens = selection(root)
        return Archive(root, label, Support(mode), tokens)
    raise ValueError("Unknown group")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix")
    parser.add_argument("groups", nargs="+")
    args = parser.parse_args()
    archive = view(Path("../runs"), args.prefix)
    for key in args.groups:
        archive.process(key)

import argparse
from collections import Counter

from telco.audit15 import rows
from telco.audit26 import partition
from telco.bank24 import KEYS
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.integrity26 import verify
from telco.loss26 import explain
from telco.order27 import save
from telco.reconcile import Snapshot
from telco.report24 import proof
from telco.report27 import read
from telco.run27 import HISTORY, panels
from telco.runner import DATA
from telco.trial21 import ROOT
from telco.trial27 import locked
from telco.validation import Result
from telco.verify19 import context, hits


def preservation(x: Snapshot, y: Snapshot) -> str:
    if x.key != y.key or not x.ids or not y.ids:
        raise ValueError("Invalid pair")
    before = list(zip(x.ids, x.texts, strict=True))
    after = list(zip(y.ids, y.texts, strict=True))
    if before == after:
        return "same"
    if after[1:] != [p for p in before if p != after[0]] or len(y.ids) != len(set(y.ids)):
        raise ValueError("Parent evidence was changed or lost")
    return "added" if len(after) > len(before) else "reordered"


def changed(a: Result, b: Result, c: Result) -> str:
    if len({(x.key, x.topic, x.truth, x.family, x.kind) for x in (a, b, c)}) != 1:
        raise ValueError("Different questions")
    if a.correct == b.correct:
        if a.correct:
            return "held" if c.correct else "lost"
        return "new" if c.correct else "missed"
    label = "25" if a.correct else "26"
    return ("held" if c.correct else "lost") + label


def check(key: str) -> None:
    docs = Documents(DATABASE)
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    group = read(key)
    refs = rows(ROOT / bank)
    recent = {x.fact.family for x in rows(ROOT / "p26bank/original")}
    result: dict[str, object] = {}
    for label in ("25", "26", "27"):
        table: Counter[str] = Counter()
        for q, s, item in zip(data.questions, Snapshot.load(folders[label]), refs, strict=True):
            if item.fact.kind == "pair":
                table[proof(item.fact, context(q, s.prompt))] += 1
        result[label] = {
            "pairs": table,
            **verify(data, folders[label], docs),
            **(partition(group[label], recent) if key in KEYS else {}),
        }
    old, new = (Snapshot.load(folders[label]) for label in ("25", "27"))
    status: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    changes = []
    policy = locked()
    for i, (q, x, y) in enumerate(zip(data.questions, old, new, strict=True)):
        a, b, c = (group[label][i] for label in ("25", "26", "27"))
        status[changed(a, b, c)] += 1
        kind = preservation(x, y)
        sources[kind] += 1
        if a.correct != c.correct:
            changes.append(
                {
                    "type": c.kind,
                    "topic": c.topic,
                    "delta": 1 if c.correct else -1,
                    "source": kind,
                    "route": policy.decide(q, hits(y), 4096)[2],
                    "loss": explain(a, c) if a.correct else None,
                    "outcomes": [a.outcome, b.outcome, c.outcome],
                    "ranks": [a.support, b.support, c.support],
                }
            )
    if key in KEYS and policy.mode != "fusion":
        for arm in ("fusion", "prompt"):
            result[arm] = verify(data, ROOT / ("p27" + arm + key), docs)
    save(
        key + "_audit", {**result, "agreement": status, "preservation": sources, "changes": changes}
    )


def public() -> None:
    docs = Documents(DATABASE)
    result: dict[str, object] = {}
    for name in ("official", "repeat", "reverse"):
        data = Dataset.load(ROOT / "p21reverse.csv" if name == "reverse" else DATA / "Test.csv")
        path = ROOT / ("p27" + name)
        control = ROOT / ("p25" + name)
        sources = Counter(
            preservation(x, y)
            for x, y in zip(Snapshot.load(control), Snapshot.load(path), strict=True)
        )
        result[name] = {**verify(data, path, docs), "preservation": sources}
    for i in range(4):
        folder = ROOT / "p27cycle"
        result[f"cycle{i}"] = verify(Dataset.load(folder / f"set{i}.csv"), folder / str(i), docs)
    save("integrity", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=[*KEYS, *HISTORY, "public"])
    key = parser.parse_args().key
    if key == "public":
        public()
    else:
        check(key)

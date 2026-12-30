import argparse
import re
from collections import Counter

from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.audit15 import rows
from telco.audit26 import partition
from telco.bank24 import KEYS
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.integrity26 import verify
from telco.loss26 import explain
from telco.order28 import save, verify_change
from telco.reconcile import Snapshot
from telco.report24 import proof
from telco.report28 import outcome, read
from telco.run28 import HISTORY, panels
from telco.runner import DATA
from telco.synthesis import Fact
from telco.trial21 import ROOT
from telco.trial28 import locked
from telco.verify19 import context, hits


def support(fact: Fact, body: str) -> str:
    if fact.kind == "pair":
        names = re.findall('"([^"]+)"', fact.stem)
        values = fact.value.split(" / ")
        if len(names) == 3 and len(values) == 2:
            a, b, col = names
            if body == f"{col}\n{a}: {values[0]}\n{b}: {values[1]}":
                return "bound"
    return proof(fact, body)


def preservation(q: Question, x: Snapshot, y: Snapshot, route: str) -> str:
    verify_change(q, x, y)
    same = context(q, x.prompt) == context(q, y.prompt)
    if route in ("compact", "parent", "budget") and not same:
        raise ValueError("Unintended context drift")
    if route in ("parent", "budget") and x.prompt != y.prompt:
        raise ValueError("Unexpected fallback prompt")
    return "same" if same else "replaced"


def check(key: str) -> None:
    docs = Documents(DATABASE)
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    group = read(key)
    refs = rows(ROOT / bank)
    recent = {x.fact.family for x in rows(ROOT / "p27bank/original")}
    result: dict[str, object] = {}
    for label in ("27", "28"):
        table: Counter[str] = Counter()
        for q, s, item in zip(data.questions, Snapshot.load(folders[label]), refs, strict=True):
            if item.fact.kind == "pair":
                table[support(item.fact, context(q, s.prompt))] += 1
        result[label] = {
            "pairs": table,
            **verify(data, folders[label], docs),
            **(partition(group[label], recent) if key in KEYS else {}),
        }
    old, new = (Snapshot.load(folders[label]) for label in ("27", "28"))
    status: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    changes = []
    policy = locked()
    for i, (q, x, y) in enumerate(zip(data.questions, old, new, strict=True)):
        a, c = group["27"][i], group["28"][i]
        status[outcome(a, c)[0]] += 1
        route = policy.decide(q, hits(y), 4096)[2]
        kind = preservation(q, x, y, route)
        sources[kind] += 1
        if a.correct != c.correct:
            changes.append(
                {
                    "type": c.kind,
                    "topic": c.topic,
                    "delta": 1 if c.correct else -1,
                    "source": kind,
                    "route": route,
                    "loss": explain(a, c) if a.correct else None,
                    "outcomes": [a.outcome, c.outcome],
                    "ranks": [a.support, c.support],
                }
            )
    save(
        key + "_audit", {**result, "agreement": status, "preservation": sources, "changes": changes}
    )


def public() -> None:
    docs = Documents(DATABASE)
    result: dict[str, object] = {}
    for name in ("official", "repeat", "reverse"):
        data = Dataset.load(ROOT / "p21reverse.csv" if name == "reverse" else DATA / "Test.csv")
        path = ROOT / ("p28" + name)
        control = ROOT / ("p27" + name)
        sources: Counter[str] = Counter()
        policy = locked()
        for q, x, y in zip(
            data.questions, Snapshot.load(control), Snapshot.load(path), strict=True
        ):
            route = policy.decide(q, hits(y), 4096)[2]
            sources[preservation(q, x, y, route)] += 1
        result[name] = {**verify(data, path, docs), "preservation": sources}
    for i in range(4):
        folder = ROOT / "p28cycle"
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

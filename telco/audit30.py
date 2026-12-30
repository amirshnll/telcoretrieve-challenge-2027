import argparse
from collections import Counter

from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.audit15 import rows
from telco.audit26 import partition
from telco.audit28 import preservation, support
from telco.bank24 import KEYS
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.integrity26 import verify
from telco.loss26 import explain
from telco.order30 import save
from telco.reconcile import Snapshot
from telco.report28 import outcome
from telco.report30 import read
from telco.run30 import HISTORY, panels
from telco.runner import DATA
from telco.trial21 import ROOT
from telco.trial30 import locked
from telco.verify19 import context, hits


def validate(q: Question, x: Snapshot, y: Snapshot, route: str) -> str:
    if route not in ("parent", "budget", "rows", "quantity", "actor"):
        raise ValueError("Unknown evidence route")
    if q.options and x != y:
        raise ValueError("Changed choice prompt")
    status = preservation(q, x, y, route)
    if status != "same":
        raise ValueError("Changed evidence")
    if x.prompt != y.prompt:
        prefix, sep, _ = x.prompt.rpartition(q.question + "\n")
        if (
            not sep
            or not y.prompt.startswith(prefix + sep)
            or not y.prompt.endswith("TRUE or FALSE?")
        ):
            raise ValueError("Changed question or template")
    return status


def check(key: str) -> None:
    docs = Documents(DATABASE)
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    group = read(key)
    refs = rows(ROOT / bank)
    recent = {x.fact.family for x in rows(ROOT / "p29bank/original")}
    result: dict[str, object] = {}
    for label in ("29", "30"):
        table: Counter[str] = Counter()
        for q, s, item in zip(data.questions, Snapshot.load(folders[label]), refs, strict=True):
            if item.fact.kind == "pair":
                table[support(item.fact, context(q, s.prompt))] += 1
        result[label] = {
            "pairs": table,
            **verify(data, folders[label], docs),
            **(partition(group[label], recent) if key in KEYS else {}),
        }
    old, new = (Snapshot.load(folders[label]) for label in ("29", "30"))
    status: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    changes = []
    policy = locked()
    for i, (q, x, y) in enumerate(zip(data.questions, old, new, strict=True)):
        a, c = group["29"][i], group["30"][i]
        status[outcome(a, c)[0]] += 1
        route = policy.decide(q, hits(y), 4096)[2]
        kind = validate(q, x, y, route)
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
        path = ROOT / ("p30" + name)
        control = ROOT / ("p29" + name)
        sources: Counter[str] = Counter()
        policy = locked()
        for q, x, y in zip(
            data.questions, Snapshot.load(control), Snapshot.load(path), strict=True
        ):
            route = policy.decide(q, hits(y), 4096)[2]
            sources[validate(q, x, y, route)] += 1
        result[name] = {**verify(data, path, docs), "preservation": sources}
    for i in range(4):
        folder = ROOT / "p30cycle"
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

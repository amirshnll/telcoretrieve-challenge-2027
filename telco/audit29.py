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
from telco.order29 import save
from telco.policy25 import shell
from telco.reconcile import Snapshot
from telco.report28 import outcome
from telco.report29 import read
from telco.run29 import HISTORY, panels
from telco.runner import DATA
from telco.trial21 import ROOT
from telco.trial29 import locked
from telco.verify19 import context, hits


def validate(q: Question, x: Snapshot, y: Snapshot, route: str) -> str:
    if route not in ("parent", "budget", "rows", "restore", "term", "actor"):
        raise ValueError("Unknown evidence route")
    if q.options and x != y:
        raise ValueError("Changed choice prompt")
    status = preservation(q, x, y, route)
    if route in ("restore", "actor", "term"):
        line = context(q, y.prompt)
        if not any(line in t for t in y.texts):
            raise ValueError("Ungrounded statement")
    if route == "restore" and shell(q, x.prompt) != shell(q, y.prompt):
        raise ValueError("Template drift")
    return status


def check(key: str) -> None:
    docs = Documents(DATABASE)
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    group = read(key)
    refs = rows(ROOT / bank)
    recent = {x.fact.family for x in rows(ROOT / "p28bank/original")}
    result: dict[str, object] = {}
    for label in ("28s", "29"):
        table: Counter[str] = Counter()
        for q, s, item in zip(data.questions, Snapshot.load(folders[label]), refs, strict=True):
            if item.fact.kind == "pair":
                table[support(item.fact, context(q, s.prompt))] += 1
        result[label] = {
            "pairs": table,
            **verify(data, folders[label], docs),
            **(partition(group[label], recent) if key in KEYS else {}),
        }
    if key in KEYS:
        result["diagnostic"] = verify(data, ROOT / ("p29check" + key), docs)
    old, new = (Snapshot.load(folders[label]) for label in ("28s", "29"))
    status: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    changes = []
    policy = locked()
    for i, (q, x, y) in enumerate(zip(data.questions, old, new, strict=True)):
        a, c = group["28s"][i], group["29"][i]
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
        path = ROOT / ("p29" + name)
        control = ROOT / ("p28s" + name)
        sources: Counter[str] = Counter()
        policy = locked()
        for q, x, y in zip(
            data.questions, Snapshot.load(control), Snapshot.load(path), strict=True
        ):
            route = policy.decide(q, hits(y), 4096)[2]
            sources[validate(q, x, y, route)] += 1
        result[name] = {**verify(data, path, docs), "preservation": sources}
    for i in range(4):
        folder = ROOT / "p29cycle"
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

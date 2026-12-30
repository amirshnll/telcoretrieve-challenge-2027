from collections import Counter, defaultdict

from telco.audit15 import rows
from telco.bank24 import KEYS
from telco.compare26 import retrieval
from telco.diagnose import Dataset
from telco.order26 import save
from telco.reconcile import Snapshot
from telco.report24 import proof
from telco.report26 import read
from telco.run26 import HISTORY, panels
from telco.runner import DATA
from telco.signals26 import Need, inspect
from telco.study19 import summary
from telco.trial21 import ROOT
from telco.validation import Result
from telco.verify19 import context


def verify(query: str, snap: Snapshot) -> dict[str, bool]:
    need = Need.parse(query)
    if not 1 <= len(snap.ids) <= 5 or len(snap.ids) != len(set(snap.ids)):
        raise ValueError("Invalid retrieval")
    if len(set(snap.texts)) != len(snap.ids) or not all(need.accepts(d) for d in snap.ids):
        raise ValueError("Incorrect scope or duplicate text")
    features = [inspect(need, text) for text in snap.texts]
    values: dict[str, set[str]] = defaultdict(set)
    for f in features:
        for name, value in f.facts:
            values[name].add(value)
    return {
        "cited": bool(need.citation),
        "part": bool(need.citation and need.citation.part),
        "anchored": bool(need.anchors),
        "found": any(f.anchors for f in features),
        "heading": any(f.heading for f in features),
        "numeric": any(f.numeric for f in features),
        "multi": any(f.rows >= 2 for f in features),
        "conflict": any(len(v) > 1 for v in values.values()),
    }


def partition(group: list[Result], seen: set[str]) -> dict[str, dict[str, object]]:
    result = {}
    for name, present in (("overlap", True), ("outside", False)):
        subset = [x for x in group if (x.family in seen) == present]
        result[name] = {
            **summary(subset),
            **retrieval(subset),
            "families": len({x.family for x in subset}),
        }
    return result


def scope(data: Dataset, label: str) -> dict[str, int]:
    snaps = Snapshot.load(ROOT / ("p26" + label))
    total: Counter[str] = Counter()
    for q, snap in zip(data.questions, snaps, strict=True):
        if q.id != snap.key:
            raise ValueError("ID drift")
        total.update({k: int(v) for k, v in verify(q.question, snap).items()})
    return {"n": len(snaps), **total}


def analyze(key: str) -> None:
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    facts = rows(ROOT / bank)
    group = read(key)
    seen = {x.fact.family for x in rows(ROOT / "p25bank/original")}
    results: dict[str, object] = {"scope": scope(data, key)}
    for label, path in folders.items():
        labels: Counter[str] = Counter()
        for q, snap, item in zip(data.questions, Snapshot.load(path), facts, strict=True):
            if item.fact.kind == "pair":
                labels[proof(item.fact, context(q, snap.prompt))] += 1
        results[label] = {"pairs": labels}
        if key in KEYS:
            results[label] = {"pairs": labels, **partition(group[label], seen)}
    save(key + "_audit", results)


if __name__ == "__main__":
    save(
        "scope",
        {
            k: scope(
                Dataset.load(ROOT / "p21reverse.csv" if k == "reverse" else DATA / "Test.csv"), k
            )
            for k in ("official", "repeat", "reverse")
        },
    )
    for key in (*KEYS, *HISTORY):
        analyze(key)

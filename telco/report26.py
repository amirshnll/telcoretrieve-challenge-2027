import argparse
import json
from collections import Counter
from hashlib import sha256
from statistics import mean

from telco.audit import audit
from telco.bank24 import KEYS
from telco.compare26 import analyze
from telco.diagnose import Dataset
from telco.order26 import check_change, save
from telco.reconcile import Snapshot
from telco.review import review
from telco.run26 import HISTORY, panels
from telco.runner import DATA
from telco.study19 import Panel, values
from telco.trial21 import ROOT
from telco.trial25 import locked
from telco.validation import Result
from telco.verify19 import hits


def transition(a: Result, b: Result) -> str:
    old, new = (1 <= x.support <= 5 for x in (a, b))
    support = ("present" if old else "recovered") if new else ("lost" if old else "absent")
    outcome = (
        ("kept" if a.correct else "fixed") if b.correct else ("lost" if a.correct else "missed")
    )
    return support + "." + outcome


def telemetry(queries: list[str], records: list[dict[str, object]]) -> dict[str, object]:
    counts = []
    times = []
    for q, r in zip(queries, records, strict=True):
        if sha256(q.encode()).hexdigest() != r["query"]:
            raise ValueError("Search order mismatch")
        depth, count, seconds = r["depth"], r["count"], r["seconds"]
        if (
            not isinstance(depth, int)
            or not isinstance(count, int)
            or not 1 <= count <= depth <= 15
        ):
            raise ValueError("Invalid retrieval depth")
        if not isinstance(seconds, float) or seconds <= 0:
            raise ValueError("Invalid time")
        counts.append(count)
        times.append(seconds)
    return {
        "n": len(counts),
        "mean_candidates": mean(counts),
        "mean_seconds": mean(times),
        "p95_seconds": sorted(times)[(95 * len(times) - 1) // 100],
        "depths": Counter(str(x["depth"]) for x in records),
        "weights": Counter(str(x["weight"]) for x in records),
        "multi": sum(int(str(x["rows"])) >= 2 for x in records),
        **{k: sum(bool(x[k]) for x in records) for k in ("numeric", "heading", "conflicting_docs")},
    }


def trace(key: str, data: Dataset) -> dict[str, object]:
    path = ROOT / ("p26" + key + ".search.jsonl")
    return telemetry(
        [q.question for q in data.questions], [json.loads(x) for x in path.read_text().splitlines()]
    )


def read(key: str) -> Panel:
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    if len(data.labels) != 200:
        raise ValueError("Unexpected count")
    panel = {}
    for label, path in folders.items():
        audit(data.source, path)
        if not (path / "score.json").is_file():
            review(ROOT / bank, path)
        panel[label] = values(data, path)
    return panel


def evaluate(key: str) -> None:
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    policy = locked()
    policy.verify(data.source, folders["26"])
    panel = read(key)
    before, after = (Snapshot.load(folders[k]) for k in ("25", "26"))
    routes: Counter[str] = Counter()
    changes: Counter[str] = Counter()
    evidence: Counter[str] = Counter()
    for i, (q, x, y) in enumerate(zip(data.questions, before, after, strict=True)):
        kind, _ = check_change(q, x, y)
        changes[kind] += 1
        _, prompt, route = policy.decide(q, hits(y), 4096)
        if prompt.input_prompt != y.prompt:
            raise ValueError("Prompt drift")
        a, b = panel["25"][i], panel["26"][i]
        evidence[transition(a, b)] += 1
        routes[route + "." + b.outcome] += 1
    save(
        key,
        {
            **analyze(panel),
            "routes": routes,
            "prompt_changes": changes,
            "transitions": evidence,
            "search": trace(key, data),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=[*KEYS, *HISTORY, "public"])
    key = parser.parse_args().key
    if key == "public":
        result = {}
        for name in ("official", "repeat", "reverse"):
            path = ROOT / "p21reverse.csv" if name == "reverse" else DATA / "Test.csv"
            result[name] = trace(name, Dataset.load(path))
        save("telemetry", result)
    else:
        evaluate(key)

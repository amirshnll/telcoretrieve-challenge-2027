import argparse
import json
from collections import Counter

from telco.audit import audit
from telco.bank24 import KEYS
from telco.compare28 import analyze
from telco.diagnose import Dataset
from telco.order28 import save, verify_change
from telco.reconcile import Snapshot
from telco.report26 import telemetry, transition
from telco.review import review
from telco.run28 import HISTORY, panels
from telco.runner import DATA
from telco.study19 import Panel, values
from telco.trial21 import ROOT
from telco.trial28 import locked
from telco.validation import Result, compare
from telco.verify19 import hits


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


def trace(key: str, data: Dataset) -> dict[str, object]:
    path = ROOT / ("p28" + key + ".search.jsonl")
    return telemetry(
        [q.question for q in data.questions], [json.loads(x) for x in path.read_text().splitlines()]
    )


def outcome(a: Result, b: Result) -> tuple[str, int]:
    pair = compare([a], [b])
    if pair.gained:
        label = "gained"
    elif pair.lost:
        label = "lost"
    else:
        label = "held" if a.correct else "missed"
    return label, a.tokens - b.tokens


def evaluate(key: str) -> None:
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    policy = locked()
    policy.verify(data.source, folders["28"])
    panel = read(key)
    before, after = (Snapshot.load(folders[k]) for k in ("27", "28"))
    effects: Counter[str] = Counter()
    routes: Counter[str] = Counter()
    changes: Counter[str] = Counter()
    evidence: Counter[str] = Counter()
    for i, (q, x, y) in enumerate(zip(data.questions, before, after, strict=True)):
        kind, _ = verify_change(q, x, y)
        changes[kind] += 1
        _, prompt, route = policy.decide(q, hits(y), 4096)
        if prompt.input_prompt != y.prompt:
            raise ValueError("Prompt drift")
        a, b = panel["27"][i], panel["28"][i]
        state, delta = outcome(a, b)
        effects[route + "." + state] += 1
        effects[route + ".tokens_saved"] += delta
        evidence[transition(a, b)] += 1
        routes[route + "." + b.outcome] += 1
    save(
        key,
        {
            **analyze(panel),
            "routes": routes,
            "prompt_changes": changes,
            "transitions": evidence,
            "effects": effects,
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

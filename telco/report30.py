import argparse
import json
from collections import Counter

from telco.audit import audit
from telco.bank24 import KEYS
from telco.compare30 import analyze, repairs
from telco.diagnose import Dataset
from telco.order30 import compare_public, save, verify_change
from telco.reconcile import Snapshot
from telco.reliability import Record
from telco.report26 import telemetry, transition
from telco.report28 import outcome
from telco.report29 import calibration
from telco.review import review
from telco.run30 import HISTORY, panels
from telco.runner import DATA
from telco.study19 import Panel, values
from telco.trial21 import ROOT
from telco.trial30 import locked
from telco.verify19 import hits

__all__ = ["calibration", "evaluate", "read", "trace"]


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
    path = ROOT / ("p30" + key + ".search.jsonl")
    return telemetry(
        [q.question for q in data.questions], [json.loads(x) for x in path.read_text().splitlines()]
    )


def evaluate(key: str) -> None:
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    policy = locked()
    policy.verify(data.source, folders["30"])
    panel = read(key)
    before, after = (Snapshot.load(folders[k]) for k in ("29", "30"))
    compare_public(list(data.questions), before, after)
    confidence = {
        k: calibration(
            panel[k],
            [
                Record(**json.loads(line))
                for line in (folders[k] / "model.jsonl").read_text().splitlines()
            ],
        )
        for k in ("29", "30")
    }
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
        a, b = panel["29"][i], panel["30"][i]
        state, delta = outcome(a, b)
        effects[route + "." + state] += 1
        effects[route + ".tokens_saved"] += delta
        evidence[transition(a, b)] += 1
        routes[route + "." + b.outcome] += 1
    save(
        key,
        {
            **analyze(panel),
            "repairs": repairs(panel["28s"], panel["29"], panel["30"]),
            "calibration": confidence,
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

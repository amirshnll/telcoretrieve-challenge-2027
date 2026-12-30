import argparse
import json
from collections import Counter

from telco.audit import audit
from telco.bank24 import KEYS
from telco.compare29 import analyze
from telco.diagnose import Dataset
from telco.order29 import compare_public, save, verify_change
from telco.policy29 import Policy
from telco.reconcile import Snapshot
from telco.reliability import Record, calibrate
from telco.report26 import telemetry, transition
from telco.report28 import outcome
from telco.review import review
from telco.run29 import HISTORY, diagnostic, panels
from telco.runner import DATA
from telco.study19 import Panel, summary, values
from telco.trial21 import ROOT
from telco.trial29 import locked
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
    path = ROOT / ("p29" + key + ".search.jsonl")
    return telemetry(
        [q.question for q in data.questions], [json.loads(x) for x in path.read_text().splitlines()]
    )


def calibration(group: list[Result], scores: list[Record]) -> dict[str, object]:
    binary = []
    correct = []
    for x, s in zip(group, scores, strict=True):
        if x.kind == "tf":
            if s.label != x.answer:
                raise ValueError("Binary score drift")
            binary.append(s)
            correct.append(x.correct)
    return calibrate(binary, correct)


def isolate(key: str, base: list[Result], snapshots: list[Snapshot]) -> None:
    bank, _ = panels(key)
    data = Dataset.load(ROOT / bank)
    path = ROOT / ("p29check" + key)
    policy = Policy(diagnostic(locked().mode))
    policy.verify(data.source, path)
    compare_public(list(data.questions), snapshots, Snapshot.load(path))
    if not (path / "score.json").is_file():
        review(ROOT / bank, path)
    rows = values(data, path)
    diff = compare(base, rows)
    save(
        key + "_diagnostic",
        {
            "mode": policy.mode,
            **summary(rows),
            "gained": diff.gained,
            "lost": diff.lost,
            "tf": summary([r for r in rows if r.kind == "tf"]),
        },
    )


def evaluate(key: str) -> None:
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    policy = locked()
    policy.verify(data.source, folders["29"])
    panel = read(key)
    before, after = (Snapshot.load(folders[k]) for k in ("28s", "29"))
    compare_public(list(data.questions), before, after)
    if key in KEYS:
        isolate(key, panel["28s"], before)
    confidence = {
        k: calibration(
            panel[k],
            [
                Record(**json.loads(line))
                for line in (folders[k] / "model.jsonl").read_text().splitlines()
            ],
        )
        for k in ("28s", "29")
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
        a, b = panel["28s"][i], panel["29"][i]
        state, delta = outcome(a, b)
        effects[route + "." + state] += 1
        effects[route + ".tokens_saved"] += delta
        evidence[transition(a, b)] += 1
        routes[route + "." + b.outcome] += 1
    save(
        key,
        {
            **analyze(panel),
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

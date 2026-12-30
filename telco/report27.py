import argparse
import json
from collections import Counter

from telco.audit import audit
from telco.bank24 import KEYS
from telco.compare27 import analyze
from telco.diagnose import Dataset
from telco.order27 import check_change, save, verify_fusion
from telco.policy27 import Policy
from telco.reconcile import Snapshot
from telco.report26 import telemetry, transition
from telco.review import review
from telco.run27 import HISTORY, panels
from telco.runner import DATA
from telco.study19 import Panel, summary, values
from telco.trial21 import ROOT
from telco.trial27 import locked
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
    path = ROOT / ("p27" + key + ".search.jsonl")
    return telemetry(
        [q.question for q in data.questions], [json.loads(x) for x in path.read_text().splitlines()]
    )


def effect(
    base: list[Result], search: list[Result], prompt: list[Result], joint: list[Result]
) -> dict[str, int]:
    a, b, c = (compare(base, x) for x in (search, prompt, joint))
    x, y, z = (v.new.correct - v.old.correct for v in (a, b, c))
    return {"retrieval": x, "prompt": y, "joint": z, "interaction": z - x - y}


def factorial(key: str, panel: Panel) -> None:
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    group = {"base": panel["25"], "joint": panel["27"]}
    policy = locked()
    for name, label, strategy in (("fusion", "27", Policy("fusion")), ("prompt", "25", policy)):
        path = ROOT / ("p27" + name + key)
        if policy.mode == "fusion":
            group[name] = panel[label]
            continue
        strategy.verify(data.source, path)
        for a, b in zip(Snapshot.load(folders[label]), Snapshot.load(path), strict=True):
            if a.ids != b.ids or a.texts != b.texts or a.key != b.key:
                raise ValueError("Ablation source drift")
        if not (path / "score.json").is_file():
            review(ROOT / bank, path)
        group[name] = values(data, path)
    save(
        key + "_factorial",
        {
            "arms": {k: summary(v) for k, v in group.items()},
            "deltas": effect(group["base"], group["fusion"], group["prompt"], group["joint"]),
        },
    )


def evaluate(key: str) -> None:
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    policy = locked()
    policy.verify(data.source, folders["27"])
    panel = read(key)
    before, after = (Snapshot.load(folders[k]) for k in ("25", "27"))
    if key in KEYS:
        factorial(key, panel)
    branch = Snapshot.load(folders["26"])
    fusion: Counter[str] = Counter()
    routes: Counter[str] = Counter()
    changes: Counter[str] = Counter()
    evidence: Counter[str] = Counter()
    for i, (q, x, y) in enumerate(zip(data.questions, before, after, strict=True)):
        fusion[verify_fusion(q, x, branch[i], y)] += 1
        kind, _ = check_change(q, x, y)
        changes[kind] += 1
        _, prompt, route = policy.decide(q, hits(y), 4096)
        if prompt.input_prompt != y.prompt:
            raise ValueError("Prompt drift")
        a, b = panel["25"][i], panel["27"][i]
        evidence[transition(a, b)] += 1
        routes[route + "." + b.outcome] += 1
    save(
        key,
        {
            **analyze(panel),
            "routes": routes,
            "prompt_changes": changes,
            "transitions": evidence,
            "fusion": fusion,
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

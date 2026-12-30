import argparse
import json
from collections import Counter
from dataclasses import replace

from telco.audit import audit
from telco.audit15 import rows
from telco.compare23 import analyze, gate, paired, pairs
from telco.control23 import FRESH
from telco.diagnose import Dataset
from telco.order23 import OUT, save
from telco.reconcile import Snapshot
from telco.review import review
from telco.run23 import CONTROLS, HISTORY, NAMES, panels
from telco.study19 import Panel, values
from telco.style22 import rephrase
from telco.trial21 import ROOT
from telco.trial23 import locked
from telco.verify19 import hits


def check_evidence(a: Snapshot, b: Snapshot) -> None:
    if (
        a.key != b.key
        or not a.ids
        or len(a.ids) != len(a.texts)
        or len(b.ids) != len(b.texts)
        or a.ids != b.ids[:len(a.ids)]
        or a.texts != b.texts[:len(a.texts)]
    ):
        raise ValueError("Mismatched evidence")


def transition(before: bool, after: bool) -> str:
    if before:
        return "retained" if after else "loss"
    return "gain" if after else "unresolved"


def read(key: str) -> Panel:
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    if len(data.labels) != (60 if key == "logic" else 200):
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
    policy.verify(data.source, folders["23"])
    panel = read(key)
    routes: Counter[str] = Counter()
    before = Snapshot.load(folders["21"])
    after = Snapshot.load(folders["23"])
    old = Snapshot.load(folders["22"])
    if len(old) != len(after):
        raise ValueError("Unmatched input")
    for i, (q, x, y) in enumerate(zip(data.questions, before, after, strict=True)):
        check_evidence(x, y)
        check_evidence(old[i], y)
        check_evidence(y, old[i])
        if q.id != y.key:
            raise ValueError("Mismatched ID")
        _, prompt, route = policy.decide(q, hits(y), 4096)
        if prompt.input_prompt != y.prompt:
            raise ValueError("Prompt drift")
        delta = transition(panel["21"][i].correct, panel["23"][i].correct)
        routes[route + "." + delta] += 1
    print(key, routes, flush=True)
    save(key, {**analyze(panel), "routes": routes})


def fixed() -> None:
    bank, folders = panels("blind")
    data = Dataset.load(ROOT / bank)
    expected = [rephrase(q) for q in data.questions]
    before = read("blind")
    after = {}
    for label in NAMES:
        src = ROOT / ("p22style" + ("21" if label == "23" else label) + ".csv")
        path = ROOT / ("p23style" if label == "23" else "p22style" + label)
        if Dataset.load(src).questions != expected:
            raise ValueError("Style mismatch")
        if label == "23":
            locked().verify(src, path)
        audit(src, path)
        new = Snapshot.load(path)
        for x, y in zip(Snapshot.load(folders[label]), new, strict=True):
            check_evidence(x, y)
            check_evidence(y, x)
        after[label] = [
            replace(x, answer=y.answer) for x, y in zip(before[label], new, strict=True)
        ]
    print("Fixed retrieval", flush=True)
    save("style", pairs(before, after))


def finish() -> None:
    left, right = (rows(ROOT / "p23bank" / k) for k in FRESH)
    if any(
        x.fact != y.fact or x.options != y.options or x.answer != y.answer
        for x, y in zip(left, right, strict=True)
    ):
        raise ValueError("Unmatched facts")
    data = {k: json.loads((OUT / (k + ".json")).read_text()) for k in (*HISTORY, *FRESH)}
    public = json.loads((OUT / "official.json").read_text())
    style = json.loads((OUT / "style.json").read_text())
    original, alternate = (read(k) for k in FRESH)
    print("Independent retrieval", flush=True)
    save("paired", pairs(original, alternate))
    counts = {k: paired(original[k], alternate[k]) for k in NAMES}
    for ref in CONTROLS:
        diff = {k: v["23"]["correct"] - v[ref]["correct"] for k, v in data.items()}
        both = counts["23"]["both"] - counts[ref]["both"]
        wording = style["23"]["rewrite"] - style[ref]["rewrite"]
        ok = gate(
            public["passed"],
            [diff[k] for k in HISTORY],
            diff["fresh"],
            diff["alternate"],
            both,
            wording,
        )
        result = {"deltas": diff, "both": both, "style": wording, "passed": ok}
        print(ref, result, flush=True)
        save("gate_" + ref, result)
    readings = [
        json.loads(line)
        for p in ROOT.glob("p23*/**/hardware.jsonl")
        for line in p.read_text().splitlines()
    ]
    peak = {k: max(x[k] for x in readings if k in x) for k in readings[0] if k != "seconds"}
    save("hardware", {"samples": len(readings), "peak": peak})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=[*FRESH, *HISTORY, "style", "finish"])
    key = parser.parse_args().key
    if key == "style":
        fixed()
    elif key == "finish":
        finish()
    else:
        evaluate(key)

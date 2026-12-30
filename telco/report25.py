import argparse
import json
from collections import Counter
from dataclasses import asdict, replace

from telco.audit import audit
from telco.audit15 import rows
from telco.bank24 import KEYS
from telco.compare23 import paired
from telco.compare25 import Gate, analyze, pairs
from telco.diagnose import Dataset
from telco.order25 import OUT, check_change, save
from telco.reconcile import Snapshot
from telco.report23 import check_evidence, transition
from telco.report24 import proof, recovery
from telco.review import review
from telco.run24 import NAMES as CONTROLS
from telco.run25 import HISTORY, NAMES, panels
from telco.study19 import Panel, values
from telco.style22 import rephrase
from telco.trial21 import ROOT
from telco.trial25 import locked
from telco.verify19 import context, hits


def movement(base: bool, old: bool, new: bool) -> str:
    if base and not old:
        return "recovered" if new else "still_wrong"
    if old and not base:
        return "kept_gain" if new else "dropped_gain"
    if base:
        return "held" if new else "new_loss"
    return "new_gain" if new else "unresolved"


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
    policy.verify(data.source, folders["25"])
    panel = read(key)
    routes: Counter[str] = Counter()
    before = Snapshot.load(folders["23"])
    after = Snapshot.load(folders["25"])
    old = Snapshot.load(folders["22"])
    tracked: Counter[str] = Counter()
    versions: Counter[str] = Counter()
    seen = (*KEYS, "previous_original", "previous_rewrite", "fresh", "alternate", "blind")
    facts = rows(ROOT / bank) if key in seen else []
    control = Snapshot.load(folders["24"])
    if len(control) != len(after):
        raise ValueError("Unmatched control")
    if len(old) != len(after):
        raise ValueError("Unmatched input")
    for i, (q, x, y) in enumerate(zip(data.questions, before, after, strict=True)):
        change_type, _ = check_change(q, x, y)
        tracked[change_type] += 1
        check_evidence(control[i], y)
        check_evidence(y, control[i])
        check_evidence(old[i], y)
        check_evidence(y, old[i])
        if q.id != y.key:
            raise ValueError("Mismatched ID")
        _, prompt, route = policy.decide(q, hits(y), 4096)
        if prompt.input_prompt != y.prompt:
            raise ValueError("Prompt drift")
        a, b = panel["23"][i], panel["25"][i]
        versions[movement(a.correct, panel["24"][i].correct, b.correct)] += 1
        delta = transition(a.correct, b.correct)
        if change := recovery(a, b):
            tracked[change] += 1
        if facts and facts[i].fact.kind == "pair":
            for label, snap in (("23", x), ("25", y)):
                support = proof(facts[i].fact, context(q, snap.prompt))
                tracked[label + "." + support] += 1
        routes[route + "." + delta] += 1
    print(key, routes, flush=True)
    save(key, {
        **analyze(panel), "routes": routes, "compression": tracked, "movement": versions,
    })


def fixed() -> None:
    bank, folders = panels("blind")
    data = Dataset.load(ROOT / bank)
    expected = [rephrase(q) for q in data.questions]
    before = read("blind")
    after = {}
    for label in NAMES:
        src = ROOT / ("p22style" + ("21" if label in ("23", "24", "25") else label) + ".csv")
        path = ROOT / (f"p{label}style" if label in ("23", "24", "25") else "p22style" + label)
        if Dataset.load(src).questions != expected:
            raise ValueError("Style mismatch")
        if label == "25":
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
    left, right = (rows(ROOT / "p25bank" / k) for k in KEYS)
    if any(
        x.fact != y.fact or x.options != y.options or x.answer != y.answer
        for x, y in zip(left, right, strict=True)
    ):
        raise ValueError("Unmatched facts")
    data = {k: json.loads((OUT / (k + ".json")).read_text()) for k in (*HISTORY, *KEYS)}
    public = json.loads((OUT / "official.json").read_text())
    style = json.loads((OUT / "style.json").read_text())
    original, alternate = (read(k) for k in KEYS)
    print("Independent retrieval", flush=True)
    save("paired", pairs(original, alternate))
    counts = {k: paired(original[k], alternate[k]) for k in NAMES}
    for ref in CONTROLS:
        diff = {k: v["25"]["correct"] - v[ref]["correct"] for k, v in data.items()}
        both = counts["25"]["both"] - counts[ref]["both"]
        wording = style["25"]["rewrite"] - style[ref]["rewrite"]
        a, b = data["original"], data["rewrite"]
        first, second = a["25"]["kinds"], b["25"]["kinds"]
        left_ref, right_ref = a[ref]["kinds"], b[ref]["kinds"]
        mc1, mc2 = first["mc"]["correct"], second["mc"]["correct"]
        tf1, tf2 = first["tf"]["correct"], second["tf"]["correct"]
        decision = Gate(
            public["passed"],
            (a["25"]["correct"], b["25"]["correct"]),
            (tf1, tf2),
            (mc1 - left_ref["mc"]["correct"], mc2 - right_ref["mc"]["correct"]),
            (tf1 - left_ref["tf"]["correct"], tf2 - right_ref["tf"]["correct"]),
            both,
            (*[diff[k] for k in HISTORY], wording),
        )
        result = {**asdict(decision), "deltas": diff, "style": wording, "passed": decision.passed()}
        print(ref, result, flush=True)
        save("gate_" + ref, result)
    readings = [
        json.loads(line)
        for p in ROOT.glob("p25*/**/hardware.jsonl")
        for line in p.read_text().splitlines()
    ]
    peak = {k: max(x[k] for x in readings if k in x) for k in readings[0] if k != "seconds"}
    save("hardware", {"samples": len(readings), "peak": peak})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=[*KEYS, *HISTORY, "style", "finish"])
    key = parser.parse_args().key
    if key == "style":
        fixed()
    elif key == "finish":
        finish()
    else:
        evaluate(key)

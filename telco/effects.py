import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.types import SearchResult

from telco.balanced import prompt
from telco.diagnose import Dataset
from telco.phase9 import PAIRS, subset
from telco.prefix_audit import Prefix, audit_pair
from telco.reconcile import Snapshot
from telco.stress import overlap
from telco.validation import compare, read


def fixed(left: list[str], right: list[str]) -> int:
    if left != right or not left or len(set(left)) != len(left):
        raise ValueError("Mismatched or repeated IDs")
    return len(left)


def impact(q: ChallengeQuestion, a: Snapshot, b: Snapshot) -> str:
    relation = Prefix.check(a, b)
    if not relation.preserved:
        return "drift"
    if not relation.appended:
        return "none"
    hits = [SearchResult(t, 0, {}, d) for t, d in zip(a.texts, a.ids, strict=True)]
    return "used" if prompt(q, hits, 4096).input_prompt != b.prompt else "unused"


def scenarios(index: int) -> set[str]:
    if not 1 <= index <= 24:
        raise ValueError("Unknown probe")
    condition = [
        "direct",
        "rephrased",
        "inclusive_or_strict",
        "inclusive_or_strict",
        "negated_inequality_or_equality",
        "negated_inequality_or_equality",
    ]
    return {condition[(index - 1) % 6], "bounds" if index <= 12 else "frame_roles"}


def evaluate(root: Path, bank: str, before: str, after: str) -> dict[str, object]:
    data = Dataset.load(root / bank)
    left, right = root / before, root / after
    a, b = Snapshot.load(left), Snapshot.load(right)
    fixed([q.id for q in data.questions], [s.key for s in a])
    fixed([s.key for s in a], [s.key for s in b])
    routes = [impact(q, x, y) for q, x, y in zip(data.questions, a, b, strict=True)]
    result: dict[str, object] = {"impact": Counter(routes)}
    if not data.labels:
        result["changed_answers"] = Counter(
            r for r, x, y in zip(routes, a, b, strict=True) if x.answer != y.answer
        )
        return result
    old, new = read(data, left), read(data, right)
    result["paired"] = compare(old, new)
    sets = defaultdict(set)
    for i, (q, r, x, y) in enumerate(zip(data.questions, routes, old, new, strict=True), 1):
        sets[r].add(x.key)
        if x.support == 0 and y.support > 0:
            sets["new_support"].add(x.key)
        if x.support > 0 and y.support == 0:
            sets["lost_support"].add(x.key)
        if not x.retained and y.retained:
            sets["retention_gain"].add(x.key)
        if x.retained and not y.retained:
            sets["retention_loss"].add(x.key)
        ref = data.references[q.id].text
        if q.options and overlap(q.question, ref) < 0.3:
            sets["low_overlap_mc"].add(x.key)
        if bank == "p9limits":
            for task in scenarios(i):
                sets[task].add(x.key)
    if bank == "p9limits":
        result["audit"] = audit_pair(data, left, right)
    result["cohorts"] = {k: subset(old, new, v) for k, v in sorted(sets.items())}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    pairs = {
        **PAIRS,
        "limits": ("p9limits", "p9limits8", "p9limits9"),
        "official": ("../data/Test.csv", "p8public", "p9public"),
    }
    summary = {}
    for name, pair in pairs.items():
        summary[name] = evaluate(args.root, *pair)
        print(name, summary[name]["impact"], flush=True)
    with args.out.open("x") as stream:
        print(json.dumps(summary, default=asdict, indent=2), file=stream)

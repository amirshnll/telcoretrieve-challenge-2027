import json
from collections import Counter
from pathlib import Path
from statistics import median

from telco.audit17 import distance
from telco.controls17 import routes
from telco.coverage16 import overlap
from telco.diagnose import Dataset
from telco.language14 import intent, parse
from telco.phase14 import impact
from telco.phase18 import Archive
from telco.reconcile import Snapshot
from telco.validation import Result, compare


def category(route: str) -> str:
    if route == "pair":
        return "ordered"
    if route.startswith("compare_"):
        return route.removeprefix("compare_")
    return "prior"


def shift(a: Snapshot, b: Snapshot) -> str:
    if (a.key, a.ids, a.texts) != (b.key, b.ids, b.texts):
        raise ValueError("Unmatched input")
    if a.prompt == b.prompt:
        if a.answer != b.answer:
            raise ValueError("Inconsistent inference")
        return "same"
    return "prompt" if a.answer == b.answer else "answer"


def buckets(a: list[Result], b: list[Result], tags: list[str]) -> dict[str, dict[str, int | float]]:
    compare(a, b)
    labels = [category(t) for t in tags]
    if len(labels) != len(a):
        raise ValueError("Missing logs")
    result = {}
    for k in sorted(set(labels)):
        x, y = ([r for r, l in zip(g, labels, strict=True) if l == k] for g in (a, b))
        result[k] = {"n": len(x), **impact(x, y)}
    return result


def analyze(root: Path, name: str, prefix: str, src: Path) -> dict[str, object]:
    data = Dataset.load(src)
    stable, trial = root / (prefix + "17s"), root / (prefix + "18")
    if name == "official":
        trial = root / prefix
        if data.labels:
            raise ValueError("Official data are unlabeled")
    tags = routes(trial)
    groups: Counter[str] = Counter()
    changed: Counter[str] = Counter()
    distribution: Counter[str] = Counter()
    coverage: Counter[str] = Counter()
    fractions = []
    for q, a, b, t in zip(
        data.questions, Snapshot.load(stable), Snapshot.load(trial), tags, strict=True
    ):
        if q.id != a.key:
            raise ValueError("Different question")
        stem = parse(q.question).stem
        fraction = overlap(stem, a.texts)
        if fraction is not None:
            fractions.append(fraction)
        change = shift(a, b)
        changed[change] += 1
        groups[category(t)] += 1
        distribution[intent(stem, q.options)] += 1
        if change != "same":
            coverage["mc" if q.options else "tf"] += 1
    obj: dict[str, object] = {
        "n": len(tags),
        "routes": groups,
        "changes": changed,
        "prompts_changed": changed["prompt"] + changed["answer"],
        "affected": coverage,
        "intent": distribution,
        "eligible": len(fractions),
        "median_overlap": median(fractions) if fractions else None,
    }
    if name != "official":
        panel = Archive(root).panel(name)
        obj["contribution"] = buckets(panel["17s"], panel["18"], tags)
    return obj


if __name__ == "__main__":
    root = Path("../runs")
    info = {
        name: analyze(root, name, prefix, root / file)
        for name, prefix, file in (
            ("main", "p18ref", "p18blind"),
            ("alt", "p18alt", "p18rewrite"),
            ("official", "p18public", "../data/Test.csv"),
        )
    }
    for k in ("main", "alt"):
        for feature in ("routes", "intent"):
            x, y = info[k][feature], info["official"][feature]
            if not isinstance(x, Counter) or not isinstance(y, Counter):
                raise TypeError("Invalid frequencies")
            info[k][feature + "_tv"] = distance(x, y)
    (root / "p18transfer.json").write_text(json.dumps(info, indent=2) + "\n")
    for k, v in info.items():
        print(k, v["routes"], v["changes"], v["median_overlap"])

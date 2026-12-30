import json
from collections import Counter

from telco.audit import audit
from telco.audit15 import rows
from telco.diagnose import Dataset
from telco.reconcile import Snapshot
from telco.report22 import NAMES, OUT, common, panels, save
from telco.study19 import values
from telco.style22 import rephrase
from telco.trial21 import ROOT
from telco.validation import Result, compare


def aligned(question: str, trace: str, key: str) -> bool:
    return question == trace and question.rsplit("-", 1)[-1] == key


def style_type(old: str, new: str) -> str:
    if old == new:
        raise ValueError("Identical wording")
    if new in ("Select the answer. " + old, "Evaluate this claim. " + old):
        return "prefix"
    return "substitution"


def paired(group: list[Result], answers: list[str]) -> dict[str, int]:
    if not group or len({x.key for x in group}) != len(group):
        raise ValueError("Duplicate or empty group")
    result: Counter[str] = Counter()
    for x, y in zip(group, answers, strict=True):
        result["original"] += int(x.correct)
        result["rewrite"] += int(y == x.truth)
        result["both"] += int(x.correct and y == x.truth)
        result["same"] += int(y == x.answer)
        result["n"] += 1
    return dict(result)


def analyze() -> None:
    data, folders = panels("blind")
    facts = rows(data.source.parent)
    tags = [r.fact.kind for r in facts]
    stems = [rephrase(q) for q in data.questions]
    styles = [
        style_type(q.question, r.question)
        for q, r in zip(data.questions, stems, strict=True)
    ]
    table = {k: values(data, p) for k, p in folders.items()}
    revised = {}
    for k in NAMES:
        src = ROOT / ("p22style" + k + ".csv")
        folder = ROOT / ("p22style" + k)
        audit(src, folder)
        if Dataset.load(src).questions != stems:
            raise ValueError("Wrong question set")
        results = Snapshot.load(folder)
        for q, x, y in zip(stems, table[k], results, strict=True):
            if not aligned(q.id, y.key, x.key) or x.truth != data.labels[q.id]:
                raise ValueError("Unmatched questions")
        revised[k] = [y.answer for y in results]
        expected = json.loads((OUT / ("style" + k + ".json")).read_text())
        if paired(table[k], revised[k]) != expected:
            raise ValueError("Wording counts disagree")
    for group, labels in (("source", tags), ("wording", styles)):
        if len(labels) != 200:
            raise ValueError("Incomplete panel")
        report = {}
        for tag in sorted(set(labels)):
            idx = [i for i, t in enumerate(labels) if t == tag]
            sample = {k: [table[k][i] for i in idx] for k in NAMES}
            change = compare(sample["21"], sample["22"])
            report[tag] = {
                "models": {
                    k: paired(sample[k], [revised[k][i] for i in idx]) for k in NAMES
                },
                "gained": change.gained,
                "lost": change.lost,
                "errors22": change.new.errors,
                "shared": common(
                    [[x.correct for x in sample[k]] for k in NAMES[:-1]],
                    [x.correct for x in sample["22"]],
                ),
            }
            print(group, tag, change.old.correct, change.new.correct, change.new.n)
        save(group, report)


if __name__ == "__main__":
    analyze()

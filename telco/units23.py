from collections import Counter

from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.audit15 import rows
from telco.blend22 import selected
from telco.diagnose import Dataset
from telco.meaning import VALUE, Measure
from telco.order20 import policy
from telco.order23 import save
from telco.policy23 import Policy
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.report23 import check_evidence
from telco.run21 import replay
from telco.run23 import NAMES, panels
from telco.runner import DATA
from telco.trial20 import run, write_set
from telco.trial21 import ROOT
from telco.trial21 import locked as old
from telco.trial23 import locked

TARGETS = {
    "ms": "s",
    "s": "ms",
    "second": "ms",
    "seconds": "ms",
    "hour": "s",
    "hours": "s",
    "min": "s",
    "minute": "s",
    "minutes": "s",
    "MHz": "kHz",
    "kHz": "Hz",
    "Hz": "kHz",
    "octet": "bits",
    "octets": "bits",
    "byte": "bits",
    "bytes": "bits",
}


def convert(text: str) -> str:
    m = VALUE.fullmatch(text)
    if not m or m[2] not in TARGETS:
        return ""
    measure = Measure.parse(m[1], m[2])
    result = measure.render(TARGETS[m[2]])
    if Measure.parse(*result.split()) != measure:
        raise ValueError("Nonreversible quantity")
    return result


def transform(q: Question) -> Question | None:
    if q.options:
        values = {k: convert(v) for k, v in q.options.items()}
        if not all(values.values()) or len(set(values.values())) != len(values):
            return None
        return Question(q.id, q.question, values)
    matches = list(VALUE.finditer(q.question))
    if len(matches) != 1 or not (value := convert(matches[0][0])):
        return None
    return Question(q.id, q.question.replace(matches[0][0], value, 1), {})


def evaluate() -> None:
    bank, folders = panels("fresh")
    data = Dataset.load(ROOT / bank)
    subset = []
    original = {}
    for q, x in zip(data.questions, rows(ROOT / bank), strict=True):
        if x.fact.kind == "number" and (r := transform(q)):
            subset.append(r)
            original[r.question] = q.question
    if not subset or len(original) != len(subset):
        raise ValueError("Invalid unit set")
    src = ROOT / "p23units.csv"
    write_set(src, subset)
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    engines = {"21": old(), "22": selected(), "23": locked(), "units": Policy("units")}
    report = {}
    for label in (*NAMES, "units"):
        ref = folders["23" if label == "units" else label]
        before = {s.key: s for s in Snapshot.load(ref)}
        search = replay(data, ref.name)
        search.ids = {r: search.ids[q] for r, q in original.items()}
        folder = ROOT / ("p23units" + label)
        if label in engines:
            engines[label].run(src, folder, search, model)
        else:
            run(src, folder, model, search, policy(ROOT, label))
        audit(src, folder)
        totals: Counter[str] = Counter()
        for q, s in zip(subset, Snapshot.load(folder), strict=True):
            first = before[q.id]
            check_evidence(first, s)
            check_evidence(s, first)
            target = data.labels[q.id]
            totals["n"] += 1
            totals["converted"] += int(s.answer == target)
            if label != "units":
                totals["original"] += int(first.answer == target)
                totals["both"] += int(first.answer == s.answer == target)
                totals["same"] += int(first.answer == s.answer)
        print("unit", label, totals, flush=True)
        report[label] = totals
    save("conversion", report)


if __name__ == "__main__":
    evaluate()

import argparse
import json
from pathlib import Path

from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.challenger20 import locked as second_choice
from telco.diagnose import DATABASE, Dataset
from telco.eighteen import Policy as Previous
from telco.guard20 import Guard
from telco.precision19 import Precision
from telco.reconcile import Snapshot
from telco.reliability import Meter, records
from telco.replay import Replay
from telco.reserve19 import Balanced
from telco.rotation19 import permutation, transform
from telco.run20 import locked as first_choice
from telco.runner import DATA, Builder
from telco.support20 import Support, selection
from telco.trial20 import run, unpack, write_set
from telco.twenty import Policy

NAMES = {
    "18a": "a18public",
    "19b": "b19official",
    "19c": "c19official",
    "20a": "p20official",
    "20b": "b20official",
    "20c": "c20official",
}
REUSED = {"18a": "18a", "19b": "b19", "19c": "c19"}
Panel = tuple[list[Question], list[Snapshot]]


def variations(original: list[Question], first: list[Question]) -> list[list[Question]]:
    permutation(original, first)
    groups: list[list[Question]] = [first]
    for q, r in zip(original, first, strict=True):
        variants = [transform(q, i) for i in range(1, len(q.options))]
        if r not in variants:
            raise ValueError("Noncyclic change")
        variants.remove(r)
        for i, v in enumerate(variants, 1):
            if len(groups) == i:
                groups.append([])
            groups[i].append(v)
    return groups


def stability(
    original: list[Question], before: list[Snapshot], groups: list[Panel]
) -> dict[str, int]:
    expected = variations(original, groups[0][0])
    if expected != [qs for qs, _ in groups]:
        raise ValueError("Coverage mismatch")
    lookup = {q.id: (q, x) for q, x in zip(original, before, strict=True)}
    if len(lookup) != len(original):
        raise ValueError("Duplicate ID")
    correct = set(lookup)
    total = equal = initial = letter = 0
    for i, (queries, responses) in enumerate(groups):
        for r, y in zip(queries, responses, strict=True):
            q, x = lookup[r.id]
            if x.ids != y.ids or x.texts != y.texts:
                raise ValueError("Evidence drift")
            same = unpack(q, x) == unpack(r, y)
            total += 1
            equal += int(same)
            initial += int(same and i == 0)
            letter += int(x.answer == y.answer)
            if not same:
                correct.discard(q.id)
    return {
        "first": initial,
        "same": equal,
        "pairs": total,
        "all": len(correct),
        "letter": letter,
        "n": len(lookup),
    }


def policy(root: Path, label: str) -> Builder:
    if label == "18a":
        return Previous("align")
    if label == "19b":
        return Balanced("careful")
    if label == "19c":
        return Precision("medium")
    if label == "20a":
        return Policy(first_choice(root).mode)
    if label == "20b":
        return Guard(second_choice(root).mode)
    if label == "20c":
        return Support(selection(root)[0])
    raise ValueError("Unknown version")


def assess(root: Path, label: str, model: Meter) -> None:
    data = Dataset.load(DATA / "Test.csv")
    qs = [q for q in data.questions if q.options]
    if data.labels or len(qs) != 50:
        raise ValueError("Invalid source")
    old = root / "p19rotation"
    first = Dataset.load(old / "rotated.csv").questions
    folder = root / ("p20order" + label)
    folder.mkdir()
    original = root / NAMES[label]
    audit(data.source, original)
    before = [x for q, x in zip(data.questions, Snapshot.load(original), strict=True) if q.options]
    search = Replay(DATABASE, original / "trace.jsonl", data.source)
    engine = policy(root, label)
    groups = []
    for i, group in enumerate(variations(qs, first)):
        if not i and label in REUSED:
            path = old / "rotated.csv"
            src = old / REUSED[label]
            audit(path, src)
            records(src)
            results = Snapshot.load(src)
        else:
            path = folder / f"set{i}.csv"
            write_set(path, group)
            results = run(path, folder / str(i), model, search, engine)
        groups.append((group, results))
    stats = stability(qs, before, groups)
    if label in REUSED:
        prior = json.loads((root / "p19rotation.json").read_text())
        if stats["first"] != prior[REUSED[label]]["same_choice"]:
            raise ValueError("Historical drift")
    (folder / "report.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(label, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", choices=NAMES)
    names = parser.parse_args().names
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for name in names:
        assess(Path("../runs"), name, model)

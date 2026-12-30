import argparse
import json

from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.candidate19 import Candidate
from telco.cycle20 import accuracy, load
from telco.diagnose import DATABASE, Dataset
from telco.mapping21 import protected
from telco.order20 import policy, stability, variations
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.replay import Replay
from telco.runner import DATA
from telco.runner15 import Run
from telco.support20 import Support
from telco.trial20 import run, write_set
from telco.trial21 import ROOT, Search, locked
from telco.verify20 import Origin

PANELS = ("official", "primary", "stress", "confirmation", "transfer", "rewrite")


def sources(name: str) -> tuple[str, str, str]:
    if name == "official":
        return "../data/Test.csv", "a18public", "c20official"
    if name in ("primary", "stress"):
        return "p20bank/" + name, "p20" + name + "18a", "c20" + name
    if name == "confirmation":
        return "p20confirm", "p20final18a", "p20final20c"
    if name in ("transfer", "rewrite"):
        return "p21bank/" + name, "p21" + name + "18a", "p21" + name + "20c"
    raise ValueError("Invalid panel")


def alternate(q: Question) -> Question:
    if protected(q):
        return q
    values = list(q.options.values())
    return Question(q.id, q.question, dict(zip(q.options, reversed(values), strict=True)))


def live() -> Search:
    return Candidate(ROOT, Support("26")).search(Run("", "", "", "26"), DATA / "Test.csv")


def replay(data: Dataset, name: str) -> Replay:
    audit(data.source, ROOT / name)
    return Replay(DATABASE, ROOT / name / "trace.jsonl", data.source)


def execute(name: str, model: Meter) -> None:
    strategy = locked()
    if name in ("repeat", "official"):
        strategy.run(DATA / "Test.csv", ROOT / ("p21" + name), live(), model)
        return
    bank, ref, prev = sources(name)
    if name in ("transfer", "rewrite"):
        Candidate(ROOT, Origin("align")).evaluate(Run(bank, "", ref, "align"), model)
        Candidate(ROOT, Support("26")).evaluate(Run(bank, ref, prev, "26"), model)
    data = Dataset.load(ROOT / bank)
    strategy.run(data.source, ROOT / ("p21" + name), replay(data, ref), model)


def reverse(model: Meter) -> None:
    data = Dataset.load(DATA / "Test.csv")
    path = ROOT / "p21reverse.csv"
    write_set(path, [alternate(q) for q in data.questions if q.options])
    locked().run(path, ROOT / "p21reverse", live(), model)
    for label, ref in zip(("18a", "20c"), sources("official")[1:], strict=True):
        run(path, ROOT / ("p21reverse" + label), model, replay(data, ref), policy(ROOT, label))


def match_panel(original: list[Question], stress: list[Question]) -> list[Question]:
    aligned = []
    for q, r in zip(original, stress, strict=True):
        if (
            r.id != q.id.replace("primary-", "stress-", 1)
            or not q.id.startswith("primary-")
            or q.question != r.question
            or sorted(q.options.values()) != sorted(r.options.values())
        ):
            raise ValueError("Unpaired primary and stress questions")
        aligned.append(Question(q.id, r.question, r.options))
    return aligned


def cycle(name: str, model: Meter) -> None:
    data = Dataset.load(ROOT / sources(name)[0])
    original = "p21" + name
    initial, base = load(ROOT, original, data)
    if name == "official":
        first = Dataset.load(ROOT / "p19rotation/rotated.csv").questions
    else:
        first = [q for q in Dataset.load(ROOT / "p20bank/stress").questions if q.options]
        first = match_panel(initial, first)
    search = replay(data, original)
    folder = ROOT / ("p21cycle" + name)
    folder.mkdir()
    groups = []
    for i, group in enumerate(variations(initial, first)):
        path = folder / f"set{i}.csv"
        write_set(path, group)
        locked().run(path, folder / str(i), search, model)
        groups.append((group, Snapshot.load(folder / str(i))))
    report: dict[str, object] = {}
    if name == "official":
        report.update(stability(initial, base, groups))
    else:
        report.update(accuracy([(initial, base), *groups], data.labels))
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "tasks", nargs="+", choices=[*PANELS, "repeat", "reverse", "order", "cycle"]
    )
    args = parser.parse_args()
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for task in args.tasks:
        if task in ("order", "cycle"):
            cycle("official" if task == "order" else "primary", model)
        elif task == "reverse":
            reverse(model)
        else:
            execute(task, model)

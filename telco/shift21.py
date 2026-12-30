from collections import Counter

from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.seed import set_all_seeds

from telco.diagnose import Dataset
from telco.language14 import intent, normalized, parse, profile
from telco.order20 import policy
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.report21 import LABELS, OUT, paths, save
from telco.run21 import PANELS, live, replay, sources
from telco.runner import DATA
from telco.trial20 import run, write_set
from telco.trial21 import ROOT, locked
from telco.verify16 import drift_counts


def distance(a: list[str], b: list[str]) -> float:
    if not a or not b:
        raise ValueError("Empty profile")
    x, y = Counter(a), Counter(b)
    return sum(abs(x[k] / len(a) - y[k] / len(b)) for k in sorted(x.keys() | y.keys())) / 2


def normalize(q: Question) -> Question:
    return Question(q.id, normalized(q.question), q.options)


def groups(qs: list[Question]) -> list[str]:
    return [intent(parse(q.question).stem, q.options) for q in qs]


def study() -> None:
    OUT.mkdir(exist_ok=True)
    data = Dataset.load(DATA / "Test.csv")
    if data.labels or len(data.questions) != 100:
        raise ValueError("Invalid public data")
    info = {}
    for key in PANELS:
        qs = Dataset.load(ROOT / sources(key)[0]).questions
        info[key] = {**profile(qs), "intent_tv": distance(groups(data.questions), groups(qs))}
    save("profiles", info)
    original = [q for q in data.questions if normalize(q) != q]
    altered = [normalize(q) for q in original]
    if len({q.question for q in altered}) != len(original) or not original:
        raise ValueError("Invalid normalized sample")
    path = ROOT / "p21unicode.csv"
    write_set(path, altered)
    sample = Dataset.load(path)
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    folder = ROOT / "p21unicode"
    locked().run(path, folder, live(), model)
    search = replay(sample, folder.name)
    results = {}
    for label in LABELS:
        if label == "21":
            changed = Snapshot.load(folder)
        else:
            changed = run(path, ROOT / ("p21unicode" + label), model, search, policy(ROOT, label))
        initial = {x.key: x for x in Snapshot.load(paths("official")[label])}
        base = [initial[q.id] for q in original]
        results[label] = {"n": len(base), **drift_counts(base, changed)}
    save("unicode", results)
    print(results)


if __name__ == "__main__":
    study()

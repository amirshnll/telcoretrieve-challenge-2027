import argparse
from dataclasses import replace
from random import Random

from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit15 import rows
from telco.bank22 import verify
from telco.compare23 import changes
from telco.contrast29 import aligned, create
from telco.diagnose import Dataset
from telco.order29 import save
from telco.policy29 import Policy
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.run29 import panels
from telco.runner import DATA
from telco.synthesis import Fact, Item
from telco.trial20 import write_set
from telco.trial21 import ROOT
from telco.trial29 import locked
from telco.verify19 import hits

KEYS = ("positive", "negative")
FOLDER = ROOT / "p29stress"


def alternate(
    f: Fact, options: tuple[str, ...], blocked: list[str], rng: Random
) -> tuple[Item, Item]:
    for i in rng.sample(range(3), 3):
        a, b = create(f, options, i, rng)
        if a.question not in blocked and b.question not in blocked:
            return a, b
    if f.kind in ("rule", "sequence", "condition"):
        a, b = create(f, options, 0, rng)
        prefix = "The specification states that "
        if prefix + a.question not in blocked and prefix + b.question not in blocked:
            return replace(a, question=prefix + a.question), replace(
                b, question=prefix + b.question
            )
    raise ValueError("No unused contrast")


def breakdown(a: list[bool], b: list[bool]) -> dict[str, int]:
    both = sum(x and y for x, y in zip(a, b, strict=True))
    return {
        "both": both,
        "only_true": sum(a) - both,
        "only_false": sum(b) - both,
        "neither": len(a) - sum(a) - sum(b) + both,
    }


def analyze(a: list[bool], b: list[bool], x: list[bool], y: list[bool]) -> dict[str, int | float]:
    return changes(
        [r and s for r, s in zip(a, b, strict=True)], [r and s for r, s in zip(x, y, strict=True)]
    )


def build() -> None:
    left = rows(ROOT / "p29bank/original")
    right = rows(ROOT / "p29bank/rewrite")
    verify(left)
    actors = tuple(
        sorted({i.fact.value for i in left if i.fact.kind in ("rule", "sequence", "condition")})
    )
    terms = tuple(sorted({i.fact.value for i in left if i.fact.kind == "gloss"}))
    blocked = [v.question for v in left + right]
    blocked.extend(q.question for q in Dataset.load(DATA / "Test.csv").questions)
    rng = Random(291317)
    pairs = []
    for a, b in zip(left, right, strict=True):
        if a.fact != b.fact:
            raise ValueError("Mismatched facts")
        pair = alternate(a.fact, terms if a.fact.kind == "gloss" else actors, blocked, rng)
        pairs.append(pair)
        blocked.extend(x.question for x in pair)
    if len(pairs) != 200:
        raise ValueError("Wrong number of pairs")
    FOLDER.mkdir()
    for i, key in enumerate(KEYS):
        questions = [Question(f"stress-{n}", p[i].question, {}) for n, p in enumerate(pairs)]
        write_set(FOLDER / (key + ".csv"), questions)


def run(key: str) -> None:
    path = FOLDER / (key + ".csv")
    data = Dataset.load(path)
    _, folders = panels("original")
    src = Snapshot.load(folders["28s"])
    cache = {q.question: hits(s) for q, s in zip(data.questions, src, strict=True)}
    if len(cache) != 200:
        raise ValueError("Duplicate claims")
    set_all_seeds(1234)
    meter = Meter.load(DATA / "gemma", "cuda:0")
    for mode, policy in (("28s", Policy("base")), ("29", locked())):
        policy.run(path, FOLDER / (key + mode), cache.__getitem__, meter)


def evaluate() -> None:
    _, folders = panels("original")
    original = Snapshot.load(folders["28s"])
    results: dict[str, list[list[bool]]] = {}
    for mode, policy in (("28s", Policy("base")), ("29", locked())):
        results[mode] = []
        for key, label in zip(KEYS, ("TRUE", "FALSE"), strict=True):
            path = FOLDER / (key + mode)
            policy.verify(FOLDER / (key + ".csv"), path)
            correct = []
            for x, y in zip(original, Snapshot.load(path), strict=True):
                aligned(x, y)
                correct.append(y.answer == label)
            results[mode].append(correct)
    save(
        "stress",
        {
            "n": len(original),
            "paired": {k: breakdown(*v) for k, v in results.items()},
            "change": analyze(*results["28s"], *results["29"]),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=["build", "report", *KEYS])
    key = parser.parse_args().key
    if key == "build":
        build()
    elif key == "report":
        evaluate()
    else:
        run(key)

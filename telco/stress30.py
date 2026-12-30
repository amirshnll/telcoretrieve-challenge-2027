import argparse
from pathlib import Path
from random import Random

from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit15 import rows
from telco.bank22 import verify
from telco.contrast29 import aligned
from telco.diagnose import Dataset
from telco.order30 import save
from telco.policy29 import Policy as Previous
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.run30 import panels
from telco.runner import DATA
from telco.stress29 import FOLDER as PRIOR
from telco.stress29 import alternate, analyze, breakdown
from telco.trial20 import write_set
from telco.trial21 import ROOT
from telco.trial30 import locked
from telco.verify19 import hits

KEYS = ("positive", "negative")
FOLDER = ROOT / "p30stress"


def files(bank: str, key: str, version: str) -> tuple[Path, Path]:
    if bank not in ("previous", "fresh") or key not in KEYS or version not in ("28s", "29", "30"):
        raise ValueError("Invalid run")
    root = PRIOR if bank == "previous" else FOLDER
    dest = FOLDER / (bank + key + version) if version == "30" else root / (key + version)
    return root / (key + ".csv"), dest


def check_pairs(a: list[bool], b: list[bool]) -> dict[str, int]:
    if len(a) != 200 or len(b) != 200:
        raise ValueError("Incomplete contrast")
    return {"true": sum(a), "false": sum(b), **breakdown(a, b)}


def build() -> None:
    left = rows(ROOT / "p30bank/original")
    right = rows(ROOT / "p30bank/rewrite")
    verify(left)
    actors = tuple(
        sorted({i.fact.value for i in left if i.fact.kind in ("rule", "sequence", "condition")})
    )
    terms = tuple(sorted({i.fact.value for i in left if i.fact.kind == "gloss"}))
    blocked = [v.question for v in left + right]
    blocked.extend(q.question for q in Dataset.load(DATA / "Test.csv").questions)
    rng = Random(301317)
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
    set_all_seeds(1234)
    meter = Meter.load(DATA / "gemma", "cuda:0")
    for bank, panel in (("previous", "bank29_original"), ("fresh", "original")):
        path, _ = files(bank, key, "30")
        data = Dataset.load(path)
        _, folders = panels(panel)
        src = Snapshot.load(folders["28s"])
        cache = {q.question: hits(s) for q, s in zip(data.questions, src, strict=True)}
        if len(cache) != 200:
            raise ValueError("Duplicate claims")
        for mode, policy in (
            ("30", locked()),
            ("29", Previous("bound")),
            ("28s", Previous("base")),
        ):
            if bank == "previous" and mode != "30":
                continue
            _, folder = files(bank, key, mode)
            policy.run(path, folder, cache.__getitem__, meter)


def evaluate() -> None:
    for bank, panel in (("previous", "bank29_original"), ("fresh", "original")):
        _, folders = panels(panel)
        original = Snapshot.load(folders["28s"])
        results: dict[str, list[list[bool]]] = {}
        for mode, policy in (
            ("30", locked()),
            ("29", Previous("bound")),
            ("28s", Previous("base")),
        ):
            results[mode] = []
            for key, label in zip(KEYS, ("TRUE", "FALSE"), strict=True):
                path, folder = files(bank, key, mode)
                policy.verify(path, folder)
                correct = []
                for x, y in zip(original, Snapshot.load(folder), strict=True):
                    aligned(x, y)
                    correct.append(y.answer == label)
                results[mode].append(correct)
        save(
            bank + "_stress",
            {
                "n": len(original),
                "paired": {k: check_pairs(*v) for k, v in results.items()},
                "change": analyze(*results["29"], *results["30"]),
                "polarity": [
                    analyze(a, a, b, b) for a, b in zip(results["29"], results["30"], strict=True)
                ],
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

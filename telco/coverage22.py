import argparse
from collections import Counter

from telco.audit import audit
from telco.claim20 import split_claim
from telco.diagnose import Dataset
from telco.evidence22 import select
from telco.language14 import intent, profile
from telco.reconcile import Snapshot
from telco.report22 import panels, save
from telco.run21 import PANELS
from telco.runner import DATA
from telco.trial21 import ROOT


def classify(retrieval: bool, prompt: bool, answer: bool) -> str:
    if answer:
        return "answer"
    if prompt:
        return "prompt"
    return "retrieval_only" if retrieval else "unchanged"


def coverage(name: str) -> dict[str, object]:
    if name == "official":
        data = Dataset.load(DATA / "Test.csv")
        a, b = ROOT / "p21official", ROOT / "p22official"
    else:
        data, paths = panels(name)
        a, b = paths["21"], paths["22"]
    for folder in (a, b):
        audit(data.source, folder)
    routes: Counter[str] = Counter()
    changed: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    for q, x, y in zip(data.questions, Snapshot.load(a), Snapshot.load(b), strict=True):
        if q.id != x.key or q.id != y.key:
            raise ValueError("ID drift")
        stem, inverted = split_claim(q.question)
        role, body = select(stem, tuple(y.texts))
        effect = classify(x.ids != y.ids, x.prompt != y.prompt, x.answer != y.answer)
        routes[role] += 1
        changed[effect] += 1
        kinds[intent(stem, q.options) + "." + effect] += 1
        if inverted:
            routes["outer_negation"] += 1
        if body and body in y.prompt and body not in x.prompt:
            routes["added_support"] += 1
    print(name, dict(routes), dict(changed), flush=True)
    return {
        "potential": dict(routes),
        "effect": dict(changed),
        "by_intent": dict(kinds),
        "profile": profile(data.questions),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()
    if args.public:
        coverage("official")
    else:
        save("coverage", {k: coverage(k) for k in (*PANELS, "dev", "blind", "logic")})

import argparse

from telco.audit15 import rows
from telco.bank24 import KEYS
from telco.diagnose import Dataset
from telco.order26 import save
from telco.reconcile import Snapshot
from telco.report24 import proof
from telco.report26 import read
from telco.run26 import HISTORY, panels
from telco.trial21 import ROOT
from telco.trial25 import locked
from telco.validation import Result
from telco.verify19 import context, hits


def explain(before: Result, after: Result) -> str:
    if (before.key, before.kind, before.topic, before.truth, before.family) != (
        after.key,
        after.kind,
        after.topic,
        after.truth,
        after.family,
    ):
        raise ValueError("Unmatched case")
    if not before.correct or after.correct:
        raise ValueError("Expected regression")
    if after.support:
        return "literal_present"
    if before.support > 5:
        return "tail_removed"
    return "top_five_removed" if before.support else "neither_literal"


def analyze(key: str) -> None:
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    facts = rows(ROOT / bank)
    panel = read(key)
    policy = locked()
    old, new = (Snapshot.load(folders[v]) for v in ("25", "26"))
    changes = []
    for i, (q, x, y) in enumerate(zip(data.questions, old, new, strict=True)):
        a, b = panel["25"][i], panel["26"][i]
        if a.correct == b.correct:
            continue
        evidence = []
        for snap, r in ((x, a), (y, b)):
            body = context(q, snap.prompt)
            evidence.append(
                {
                    "docs": len(snap.ids),
                    "rank": r.rank,
                    "literal_rank": r.support,
                    "route": policy.decide(q, hits(snap), 4096)[2],
                    "tokens": r.tokens,
                    "context": proof(facts[i].fact, body),
                    "outcome": r.outcome,
                }
            )
        changes.append(
            {
                "topic": a.topic,
                "type": a.kind,
                "delta": 1 if b.correct else -1,
                "loss": explain(a, b) if a.correct else None,
                "same_leader": x.ids[:1] == y.ids[:1],
                "common": len(set(x.ids) & set(y.ids)),
                "25": evidence[0],
                "26": evidence[1],
            }
        )
    save(key + "_changes", changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="+", choices=[*KEYS, *HISTORY])
    for key in parser.parse_args().keys:
        analyze(key)

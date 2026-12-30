import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.tokens import count_tokens

from telco.audit import audit
from telco.cycle20 import load
from telco.diagnose import Dataset
from telco.order20 import stability, variations
from telco.order23 import approved, layouts
from telco.policy25 import shell
from telco.reconcile import Snapshot
from telco.report21 import paths
from telco.run21 import alternate
from telco.runner import DATA
from telco.trial20 import unpack
from telco.trial21 import ROOT
from telco.trial25 import locked
from telco.verify16 import drift_counts
from telco.verify19 import context, hits

OUT = Path("benchmarks/phase26")


def save(key: str, obj: object) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / (key + ".json")).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def ready(tokens: int, shifts: int, reverse: int, repeated: bool, tested: int, drift: int) -> bool:
    return approved(tokens, shifts, reverse, repeated, tested, drift)


def check_change(q: Question, x: Snapshot, y: Snapshot) -> tuple[str, bool]:
    if q.id != x.key or q.id != y.key:
        raise ValueError("Mismatched ID")
    if x.prompt == y.prompt:
        if x.answer != y.answer:
            raise ValueError("Nondeterministic answer")
        return ("unchanged" if x.ids == y.ids and x.texts == y.texts else "retrieval_only"), False
    if x.ids == y.ids and x.texts == y.texts:
        raise ValueError("Prompt changed on identical retrieval")
    return (
        "evidence" if shell(q, x.prompt) == shell(q, y.prompt) else "layout"
    ), x.answer != y.answer


def exhaustive(q: Question, x: Snapshot) -> tuple[int, int]:
    policy = locked()
    n = drift = 0
    evidence = hits(x)
    for r in layouts(q):
        layout, prompt = policy.prepare(r, evidence, 4096)
        for k, text in layout.question.options.items():
            if r.options[layout.decode(k)] != text:
                raise ValueError("Invalid answer mapping")
        n += 1
        drift += int(prompt.input_prompt != x.prompt)
    return n, drift


def run() -> None:
    qs, base = load(ROOT, "p26official", Dataset.load(DATA / "Test.csv"))
    with ProcessPoolExecutor(max_workers=8) as pool:
        counts = list(pool.map(exhaustive, qs, base))
    info = {"layouts": sum(x for x, _ in counts), "drift": sum(y for _, y in counts)}
    print(info, flush=True)
    save("permutations", info)


def check() -> None:
    data = Dataset.load(DATA / "Test.csv")
    if len(data.questions) != 100 or data.labels:
        raise ValueError("Unexpected public input")
    first = ROOT / "p26official"
    second = ROOT / "p26repeat"
    policy = locked()
    for folder in (first, second):
        policy.verify(data.source, folder)
    report = audit(data.source, first)
    cost = int(report["tokens"])
    repeated = Snapshot.load(first) == Snapshot.load(second) and all(
        (first / key).read_bytes() == (second / key).read_bytes()
        for key in ("submission.csv", "model.jsonl", "mapping.jsonl")
    )
    qs, base = load(ROOT, "p26official", data)
    rot = Dataset.load(ROOT / "p19rotation/rotated.csv").questions
    folder = ROOT / "p26cycle"
    groups = []
    for i, group in enumerate(variations(qs, rot)):
        src = folder / f"set{i}.csv"
        if Dataset.load(src).questions != group:
            raise ValueError("Invalid rotation")
        policy.verify(src, folder / str(i))
        groups.append((group, Snapshot.load(folder / str(i))))
    order = stability(qs, base, groups)
    rev = ROOT / "p21reverse.csv"
    changed = Dataset.load(rev).questions
    if changed != [alternate(q) for q in qs]:
        raise ValueError("Invalid reversal")
    policy.verify(rev, ROOT / "p26reverse")
    snapshot = Snapshot.load(ROOT / "p26reverse")
    same = sum(
        unpack(q, x) == unpack(r, y) for q, x, r, y in zip(qs, base, changed, snapshot, strict=True)
    )
    info = json.loads((OUT / "permutations.json").read_text())
    before = {
        **paths("official"),
        **{v: ROOT / f"p{v}official" for v in ("22", "23", "24", "25")},
    }
    changes = {}
    for label, src in before.items():
        audit(data.source, src)
        changes[label] = drift_counts(Snapshot.load(src), Snapshot.load(first))
    routes: Counter[str] = Counter()
    effects: Counter[str] = Counter()
    saved: Counter[str] = Counter()
    prior = Snapshot.load(before["25"])
    for q, x, y in zip(data.questions, prior, Snapshot.load(first), strict=True):
        route = policy.decide(q, hits(y), 4096)[2]
        routes[route] += 1
        label, different = check_change(q, x, y)
        effects[label] += 1
        effects[label + "_answer_changes"] += int(different)
        saved[label] += count_tokens(x.prompt) - count_tokens(y.prompt)
        saved["body"] += count_tokens(context(q, x.prompt)) - count_tokens(context(q, y.prompt))
    result = {
        "audit": report,
        "repeat": repeated,
        "cyclic": order,
        "reverse": same,
        "routes": routes,
        "effects": effects,
        "tokens_saved": saved,
        "changes": changes,
        "passed": ready(cost, order["same"], same, repeated, info["layouts"], info["drift"]),
    }
    save("official", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["layouts", "check"])
    if parser.parse_args().task == "layouts":
        run()
    else:
        check()

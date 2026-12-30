import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.audit import audit
from telco.audit28 import preservation
from telco.challenge28 import candidate as locked
from telco.cycle20 import load
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.integrity26 import verify
from telco.order20 import stability, variations
from telco.order23 import layouts
from telco.order28 import ready, save, verify_change
from telco.reconcile import Snapshot
from telco.run21 import alternate
from telco.runner import DATA
from telco.trial20 import unpack
from telco.trial21 import ROOT
from telco.verify19 import hits


def inspect_pair(q: Question, x: Snapshot, y: Snapshot) -> tuple[str, bool]:
    tag, changed = verify_change(q, x, y)
    if tag == "unchanged":
        return tag, changed
    preservation(q, x, y, "compact")
    if (
        not x.prompt.startswith("Passages:\n")
        or x.prompt.removeprefix("Passages:\n").replace(
            "\n\nQuestion: " + q.question, "\n\n" + q.question, 1
        )
        != y.prompt
    ):
        raise ValueError("Unexpected public prompt edit")
    return "compact", changed


def accept(
    tokens: int, cyclic: int, reverse: int, repeat: bool, counts: list[tuple[int, int]]
) -> bool:
    return ready(
        tokens, cyclic, reverse, repeat, sum(a for a, _ in counts), sum(b for _, b in counts)
    )


def effects(qs: list[Question], old: list[Snapshot], new: list[Snapshot]) -> Counter[str]:
    result: Counter[str] = Counter()
    for q, x, y in zip(qs, old, new, strict=True):
        tag, different = inspect_pair(q, x, y)
        result[tag] += 1
        result["changed_" + ("mc" if q.options else "tf")] += int(different)
    return result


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


def check() -> None:
    data = Dataset.load(DATA / "Test.csv")
    if len(data.questions) != 100 or data.labels:
        raise ValueError("Unexpected public input")
    first = ROOT / "p28sofficial"
    second = ROOT / "p28srepeat"
    policy = locked()
    for folder in (first, second):
        policy.verify(data.source, folder)
    report = audit(data.source, first)
    cost = int(report["tokens"])
    if json.loads((ROOT / "p28schoice.json").read_text())["cost"][policy.mode] != cost:
        raise ValueError("Live cost differs from development preview")
    repeated = Snapshot.load(first) == Snapshot.load(second) and all(
        (first / key).read_bytes() == (second / key).read_bytes()
        for key in ("submission.csv", "model.jsonl", "mapping.jsonl")
    )
    qs, base = load(ROOT, "p28sofficial", data)
    rot = Dataset.load(ROOT / "p19rotation/rotated.csv").questions
    folder = ROOT / "p28scycle"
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
    policy.verify(rev, ROOT / "p28sreverse")
    snapshot = Snapshot.load(ROOT / "p28sreverse")
    same = sum(
        unpack(q, x) == unpack(r, y) for q, x, r, y in zip(qs, base, changed, snapshot, strict=True)
    )
    docs = Documents(DATABASE)
    integrity = {}
    for name in ("official", "repeat", "reverse"):
        source = Dataset.load(rev) if name == "reverse" else data
        integrity[name] = verify(source, ROOT / ("p28s" + name), docs)
    for i in range(len(groups)):
        source = Dataset.load(folder / f"set{i}.csv")
        integrity[str(i)] = verify(source, folder / str(i), docs)
    changes = effects(
        list(data.questions), Snapshot.load(ROOT / "p27official"), Snapshot.load(first)
    )
    with ProcessPoolExecutor(max_workers=8) as pool:
        counts = list(pool.map(exhaustive, qs, base))
    result = {
        "audit": report,
        "cyclic": order,
        "reverse": same,
        "repeat": repeated,
        "effects": changes,
        "integrity": integrity,
        "layouts": sum(a for a, _ in counts),
        "drift": sum(b for _, b in counts),
        "passed": accept(cost, order["same"], same, repeated, counts),
    }
    save("secondary_public", result)
    print(result, flush=True)


if __name__ == "__main__":
    check()

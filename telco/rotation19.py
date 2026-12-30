import csv
import json
from pathlib import Path
from random import Random

from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.confirm19 import archive
from telco.diagnose import DATABASE, Dataset
from telco.eighteen import Policy as Previous
from telco.monitor import Monitor
from telco.reconcile import Snapshot
from telco.reliability import Meter, records
from telco.replay import Replay
from telco.runner import DATA, Builder, Experiment
from telco.transfer19 import remap
from telco.verify16 import drift_counts


def transform(x: ChallengeQuestion, n: int) -> ChallengeQuestion:
    return ChallengeQuestion(x.id, x.question, remap(x.options, n))


def permutation(a: list[ChallengeQuestion], b: list[ChallengeQuestion]) -> int:
    for x, y in zip(a, b, strict=True):
        if (
            (x.id, x.question) != (y.id, y.question)
            or sorted(x.options.values()) != sorted(y.options.values())
            or set(x.options) != set(y.options)
            or any(x.options[k] == y.options[k] for k in x.options)
        ):
            raise ValueError("Invalid option shift")
    return len(a)


def agreement(
    a: list[ChallengeQuestion], b: list[ChallengeQuestion], old: list[Snapshot], new: list[Snapshot]
) -> int:
    permutation(a, b)
    if drift_counts(old, new)["retrieval"]:
        raise ValueError("Retrieval changed")
    out = 0
    for x, y, u, v in zip(a, b, old, new, strict=True):
        if x.id != u.key or y.id != v.key:
            raise ValueError("Question mismatch")
        out += int(x.options[u.answer] == y.options[v.answer])
    return out


def study(root: Path) -> dict[str, object]:
    data = Dataset.load(DATA / "Test.csv")
    if data.labels:
        raise ValueError("Expected unlabeled source")
    source = [x for x in data.questions if x.options]
    rng = Random(190505)
    changed = [transform(x, rng.randrange(1, len(x.options))) for x in source]
    if permutation(source, changed) != 50:
        raise ValueError("Incomplete multiple choice split")
    folder = root / "p19rotation"
    folder.mkdir()
    path = folder / "rotated.csv"
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ID", "question", "options"])
        for x in changed:
            writer.writerow([x.id, x.question, json.dumps(x.options)])
    permutation(source, Dataset.load(path).questions)
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    result: dict[str, object] = {}
    for key, ref in (
        ("17s", "p18public17s"),
        ("18a", "a18public"),
        ("p19", "p19official"),
        ("b19", "b19official"),
        ("c19", "c19official"),
    ):
        policy: Builder
        if key in ("17s", "18a"):
            policy = Previous("stable" if key == "17s" else "align")
        else:
            policy = archive(root, key).strategy
        out = folder / key
        out.mkdir()
        original = root / ref
        audit(data.source, original)
        before = [
            row for row, q in zip(Snapshot.load(original), data.questions, strict=True) if q.options
        ]
        model.journal = out / "confidence.jsonl"
        set_all_seeds(1234)
        with Monitor(out):
            search = Replay(DATABASE, original / "trace.jsonl", data.source)
            metrics = Experiment(search, model, policy).evaluate(path, out, None)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        checked = audit(path, out)
        if len(records(out)) != 50:
            raise ValueError("Missing confidences")
        count = agreement(source, changed, before, Snapshot.load(out))
        result[key] = {"same_choice": count, "n": 50, "audit": checked, "metrics": metrics}
        print(key, count, flush=True)
    return result


if __name__ == "__main__":
    root = Path("../runs")
    info = study(root)
    (root / "p19rotation.json").write_text(json.dumps(info, indent=2) + "\n")

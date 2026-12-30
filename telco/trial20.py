import argparse
import csv
import json
from pathlib import Path

from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.diagnose import DATABASE, Dataset
from telco.monitor import Monitor
from telco.reconcile import Snapshot
from telco.reliability import Meter, records
from telco.replay import Replay
from telco.rotation19 import transform
from telco.runner import DATA, Builder, Experiment
from telco.twenty import MC, TF, Policy

DEV = {"first": ("p19/p18blind", "p19/p18ref18"), "second": ("p19transfer", "extra19align")}


def subset(qs: list[Question], kind: str, n: int) -> list[Question]:
    part = [q for q in qs if bool(q.options) == (kind != "tf")]
    if len(part) != n or kind not in {"mc", "tf", "rotate"}:
        raise ValueError("Invalid sample")
    if kind == "rotate":
        return [transform(q, 1 + i % (len(q.options) - 1)) for i, q in enumerate(part)]
    return part


def write_set(path: Path, qs: list[Question]) -> None:
    with path.open("x", newline="") as out:
        w = csv.writer(out)
        w.writerow(["ID", "question", "options"])
        for q in qs:
            w.writerow([q.id, q.question, json.dumps(q.options)])
    if Dataset.load(path).questions != qs:
        raise ValueError("Data drift")


def unpack(q: Question, x: Snapshot) -> str:
    if x.key != q.id or x.answer not in (tuple(q.options) or ("TRUE", "FALSE")):
        raise ValueError("Invalid response")
    return str(q.options.get(x.answer, x.answer))


def grade(
    src: list[Question], labels: dict[str, str], qs: list[Question], rows: list[Snapshot]
) -> list[str]:
    result = []
    for q, r, x in zip(src, qs, rows, strict=True):
        if (
            q.question != r.question
            or q.id != r.id
            or sorted(q.options.values()) != sorted(r.options.values())
        ):
            raise ValueError("Changed inputs")
        truth = labels[q.id]
        val = unpack(r, x)
        result.append(val if val == q.options.get(truth, truth) else "")
    return result


def run(
    path: Path, folder: Path, model: Meter, search: Replay, strategy: Builder
) -> list[Snapshot]:
    folder.mkdir()
    model.journal = folder / "confidence.jsonl"
    set_all_seeds(1234)
    with Monitor(folder):
        report = Experiment(search, model, strategy).evaluate(path, folder, None)
    checked = audit(path, folder)
    if len(records(folder)) != checked["calls"]:
        raise ValueError("Journal mismatch")
    (folder / "metrics.json").write_text(json.dumps({**report, **checked}, indent=2) + "\n")
    return Snapshot.load(folder)


def tune(root: Path, key: str) -> None:
    bank, control = DEV[key]
    data = Dataset.load(root / bank)
    audit(data.source, root / control)
    ref = {s.key: s for s in Snapshot.load(root / control)}
    search = Replay(DATABASE, root / control / "trace.jsonl", data.source)
    out = root / ("p20dev" + key)
    out.mkdir()
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    result: dict[str, dict[str, int]] = {}
    choices: dict[str, list[str]] = {}
    for kind in ("tf", "mc", "rotate"):
        rows = subset(data.questions, kind, 100)
        before = subset(data.questions, "tf" if kind == "tf" else "mc", 100)
        path = out / (kind + ".csv")
        write_set(path, rows)
        for tag in TF if kind == "tf" else MC:
            mode = tag + "-front" if kind == "tf" else "contrast-" + tag
            name = kind + tag
            snapshots = run(path, out / name, model, search, Policy(mode))
            if any(s.ids != ref[s.key].ids or s.texts != ref[s.key].texts for s in snapshots):
                raise ValueError("Different retrieval")
            correct = grade(before, data.labels, rows, snapshots)
            picked = [unpack(q, x) for q, x in zip(rows, snapshots, strict=True)]
            result[name] = {"correct": sum(bool(v) for v in correct)}
            if kind == "tf":
                for truth in ("TRUE", "FALSE"):
                    result[name][truth] = sum(
                        bool(v) and data.labels[q.id] == truth
                        for q, v in zip(rows, correct, strict=True)
                    )
            if kind == "rotate":
                result[name]["same"] = sum(
                    a == b for a, b in zip(choices[tag], picked, strict=True)
                )
            choices[tag] = picked
            print(name, result[name], flush=True)
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=DEV)
    tune(Path("../runs"), parser.parse_args().key)

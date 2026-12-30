import json
from dataclasses import replace
from pathlib import Path
from random import Random
from time import perf_counter

from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.audit15 import rotation, rows
from telco.audit17 import extras
from telco.diagnose import DATABASE, Dataset
from telco.eighteen import Policy
from telco.integrity13 import evidence_status
from telco.monitor import Monitor, plot
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.replay import Replay
from telco.review import review
from telco.runner import DATA, Builder, Experiment
from telco.runner18 import selected
from telco.sixteen import Policy as Anchor
from telco.synthesis import Item, export
from telco.validation import Result, read
from telco.verify14 import details
from telco.verify18 import PHASES, contrast, summarize


def check(a: Item, b: Item) -> None:
    if (
        a.fact != b.fact
        or a.answer == b.answer
        or not rotation(
            ChallengeQuestion("a", a.question, a.options),
            ChallengeQuestion("b", b.question, b.options),
            a.answer,
            b.answer,
        )
    ):
        raise ValueError("Invalid rotation")


def rotate(x: Item, rng: Random) -> Item:
    if len(x.options) not in (3, 4, 5):
        raise ValueError("Expected multiple choice")
    values = list(x.options.values())
    shift = rng.randrange(1, len(values))
    opts = dict(zip(x.options, values[shift:] + values[:shift], strict=True))
    a = next(k for k, v in opts.items() if v == x.options[x.answer])
    y = replace(x, options=opts, answer=a)
    check(x, y)
    return y


def generate(root: Path, phase: str, model: Meter, data: Dataset, source: Dataset) -> None:
    base = root / ("p18ref" + phase)
    audit(source.source, base)
    out = root / ("p18rot" + phase)
    out.mkdir()
    set_all_seeds(1234)
    start = perf_counter()
    model.journal = out / "confidence.jsonl"
    search = Replay(DATABASE, base / "trace.jsonl", source.source)
    builder: Builder = (
        Anchor("anchor")
        if phase == "16"
        else Policy("stable" if phase == "17s" else selected(root))
    )
    with Monitor(out):
        meta = Experiment(search, model, builder).evaluate(data.source, out, None)
    meta.update(seconds=perf_counter() - start, origin=base.name, seed=1234)
    (out / "metrics.json").write_text(json.dumps(meta, indent=2) + "\n")
    traces = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    plot(out, [x["tokens"] for x in traces], [x["generation_s"] for x in traces])
    print(phase, review(data.source.parent, out)["accuracy"], flush=True)


def analysis(root: Path, source: Dataset, data: Dataset) -> dict[str, object]:
    items = rows(source.source.parent)
    labels = rows(data.source.parent)
    extra = extras(source.source.parent)
    keep = [i for i, x in enumerate(items) if x.options]
    if len(keep) != 100:
        raise ValueError("Incomplete task")
    for x, i in zip(labels, keep, strict=True):
        check(items[i], x)
    panel: dict[str, list[Result]] = {}
    runs = {}
    for phase in PHASES:
        builder: Builder = (
            Anchor("anchor")
            if phase == "16"
            else Policy("stable" if phase == "17s" else selected(root))
        )
        folder = root / ("p18rot" + phase)
        info = details(root, folder.name, data, builder)
        before = Snapshot.load(root / ("p18ref" + phase))
        after = Snapshot.load(folder)
        consistent = both = 0
        group = []
        for i, row, snap, item in zip(keep, read(data, folder), after, labels, strict=True):
            prev = before[i]
            if (snap.ids, snap.texts) != (prev.ids, prev.texts):
                raise ValueError("Changed evidence")
            consistent += int(items[i].options[prev.answer] == item.options[snap.answer])
            both += int(items[i].answer == prev.answer and row.correct)
            other = extra[i]
            group.append(
                evidence_status(row, snap, [item.fact, other] if other else [], item.question)
            )
        panel[phase] = group
        runs[phase] = {**info, "consistent_choice": consistent, "both_correct": both}
    return {"runs": runs, "summary": summarize(panel), "tests": contrast(panel)}


if __name__ == "__main__":
    root = Path("../runs")
    main = root / "p18blind"
    bank = root / "p18rotated"
    rng = Random(180428)
    export(bank, [rotate(x, rng) for x in rows(main) if x.options])
    source = Dataset.load(main)
    data = Dataset.load(bank)
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for phase in PHASES:
        generate(root, phase, model, data, source)
    report = analysis(root, source, data)
    (root / "p18rotation.json").write_text(json.dumps(report, indent=2) + "\n")

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.challenge.tokens import count_tokens
from open_telco_rag.types import SearchResult

from telco.context_report import unpack
from telco.diagnose import DATABASE, Dataset
from telco.monitor import Monitor, plot
from telco.phase14 import passage_only
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.replay import Replay
from telco.review import review
from telco.runner import DATA, Experiment
from telco.runner15 import Run
from telco.runner17 import selected
from telco.semantic17 import Decision
from telco.seventeen import Policy
from telco.validation import compare, describe
from telco.verify14 import details
from telco.verify17 import corrected


def cross(q: ChallengeQuestion, passages: Prompt, shell: Prompt, cap: int) -> Prompt:
    unpack(passages.input_prompt, q.question, 150)
    start, end = unpack(shell.input_prompt, q.question, 150).shell
    body = passage_only(passages.input_prompt)
    text = f"{start}Passages:\n{body}\n\nQuestion: {q.question}{end}"
    n = count_tokens(text)
    if n > min(cap, 4096):
        raise ValueError("Exceeded budget")
    return Prompt([{"role": "user", "content": text}], text, n, 1)


def schedule() -> list[Run]:
    return [
        Run(bank, old, "p17" + name + role, role)
        for bank, old, name in (("p17blind", "p17ref17", "main"), ("p17rewrite", "p17alt17", "alt"))
        for role in ("passage", "instruction")
    ]


def effect(a: int, b: int, c: int, d: int) -> dict[str, int]:
    if min(a, b, c, d) < 0:
        raise ValueError("Negative count")
    return {"passage": b - a, "instruction": c - a, "interaction": d - b - c + a, "total": d - a}


@dataclass(frozen=True)
class Intervene:
    selected: str
    role: str
    scores: dict[str, Decision]

    def __call__(self, q: ChallengeQuestion, hits: list[SearchResult], cap: int) -> Prompt:
        d = self.scores[q.id]
        a = Policy("stable").choose(q, hits, cap, d)[1]
        b = Policy(self.selected).choose(q, hits, cap, d)[1]
        if self.role == "passage":
            return cross(q, b, a, cap)
        if self.role == "instruction":
            return cross(q, a, b, cap)
        raise ValueError("Invalid intervention")


def builder(root: Path, run: Run) -> Intervene:
    journal = root / run.old / "routes.jsonl"
    items = [json.loads(line) for line in journal.read_text().splitlines()]
    return Intervene(selected(root), run.mode, {x["id"]: Decision.read(x) for x in items})


def evaluate(root: Path, run: Run, model: Meter) -> None:
    data = root / run.bank
    src = data / "questions.csv"
    out = root / run.name
    out.mkdir()
    set_all_seeds(1234)
    start = perf_counter()
    model.journal = out / "confidence.jsonl"
    with Monitor(out):
        replay = Replay(DATABASE, root / run.old / "trace.jsonl", src)
        report = Experiment(replay, model, builder(root, run)).evaluate(src, out, None)
    report.update(seconds=perf_counter() - start, source_run=run.old, mode=run.mode, seed=1234)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    traces = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    plot(out, [x["tokens"] for x in traces], [x["generation_s"] for x in traces])
    print(run.name, review(data, out)["accuracy"], flush=True)


def analysis(root: Path) -> dict[str, object]:
    info: dict[str, object] = {}
    for run in schedule():
        data = Dataset.load(root / run.bank)
        info[run.name] = details(root, run.name, data, builder(root, run))
    for bank, base, key in (
        ("p17blind", "p17stable", "primary"),
        ("p17rewrite", "p17controlalt17", "paired"),
    ):
        data = Dataset.load(root / bank)
        x, y = [r for r in schedule() if r.bank == bank]
        folders = [root / k for k in (base, x.name, y.name, x.old)]
        groups = [corrected(data, f) for f in folders]
        for group in groups[1:]:
            compare(groups[0], group)
        for snaps in zip(*(Snapshot.load(f) for f in folders), strict=True):
            for i, s in enumerate(snaps):
                for t in snaps[:i]:
                    if (s.key, s.ids, s.texts) != (t.key, t.ids, t.texts):
                        raise ValueError("Unmatched evidence")
                    if s.prompt == t.prompt and s.answer != t.answer:
                        raise ValueError("Answer drift")
        labels = json.loads((root / bank / "strata.json").read_text())
        dashboard = {}
        for tag in ("all", "quantity", "quantity_mc", "quantity_tf"):
            stats = [
                describe(
                    [
                        r
                        for r, l in zip(g, labels, strict=True)
                        if tag in ("all", l, l + "_" + r.kind)
                    ]
                )
                for g in groups
            ]
            a, b, c, d = stats
            dashboard[tag] = {
                "effect": effect(a.correct, b.correct, c.correct, d.correct),
                "cells": {
                    k: asdict(s)
                    for k, s in zip(
                        ("stable", "passage", "instruction", "both"), stats, strict=True
                    )
                },
            }
        info[key] = dashboard
    return info


if __name__ == "__main__":
    root = Path("../runs")
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["run", "analyze"])
    if parser.parse_args().step == "run":
        set_all_seeds(1234)
        model = Meter.load(DATA / "gemma", "cuda:0")
        for run in schedule():
            evaluate(root, run, model)
    else:
        results = analysis(root)
        (root / "p17factor.json").write_text(json.dumps(results, indent=2) + "\n")

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from open_telco_rag.challenge.prompt import Prompt
from open_telco_rag.challenge.questions import ChallengeQuestion as Question
from open_telco_rag.challenge.seed import set_all_seeds
from open_telco_rag.types import SearchResult

from telco.audit import audit
from telco.diagnose import DATABASE, Dataset
from telco.mapping21 import MODES, Layout, Mapped
from telco.monitor import Monitor
from telco.reconcile import Snapshot
from telco.reliability import Meter, fingerprint
from telco.replay import Replay
from telco.runner import DATA, Experiment
from telco.support20 import Support
from telco.trial20 import DEV, subset, write_set
from telco.verify19 import context, hits

ROOT = Path("../runs")
Search = Callable[[str], list[SearchResult]]


@dataclass(frozen=True)
class Trial:
    mode: str
    first: int
    second: int
    tokens: int


def choose(trials: list[Trial]) -> Trial:
    if len({x.mode for x in trials}) != len(trials) or any(
        x.mode not in MODES or x.tokens <= 0 or not 0 <= x.first <= 100 or not 0 <= x.second <= 100
        for x in trials
    ):
        raise ValueError("Invalid trial")
    return max(
        (x for x in trials if x.tokens < 10000),
        key=lambda x: (min(x.first, x.second), x.first + x.second, -x.tokens, x.mode),
    )


def validate(layout: Layout, raw: str, answer: str, back: dict[str, str]) -> None:
    if layout.back != back or layout.decode(raw) != answer:
        raise ValueError("Answer mapping drift")


@dataclass(frozen=True)
class Strategy:
    mode: str

    def prepare(self, q: Question, evidence: list[SearchResult], cap: int) -> tuple[Layout, Prompt]:
        base = Support("26")
        body = ""
        if q.options and self.mode in ("front", "last"):
            first = Layout.make(q, "alpha", "").question
            body = context(first, base(first, evidence, cap).input_prompt)
        layout = Layout.make(q, self.mode, body)
        return layout, base(layout.question, evidence, cap)

    def verify(self, source: Path, folder: Path) -> None:
        audit(source, folder)
        mapped = (folder / "mapping.jsonl").read_text().splitlines()
        scores = (folder / "model.jsonl").read_text().splitlines()
        traces = (folder / "trace.jsonl").read_text().splitlines()
        for q, x, a, b, t in zip(
            Dataset.load(source).questions,
            Snapshot.load(folder),
            mapped,
            scores,
            traces,
            strict=True,
        ):
            log, score, trace = json.loads(a), json.loads(b), json.loads(t)
            layout, prompt = self.prepare(q, hits(x), 4096)
            if (
                x.key != log["id"]
                or x.prompt != prompt.input_prompt
                or score["label"] != log["raw"]
                or x.answer != log["answer"]
                or score["digest"] != log["digest"]
                or log["digest"] != fingerprint(trace["rendered"])
            ):
                raise ValueError("Inconsistent prompt or model record")
            validate(layout, log["raw"], x.answer, log["mapping"])

    def run(self, source: Path, folder: Path, search: Search, model: Meter) -> None:
        folder.mkdir()
        model.journal = folder / "model.jsonl"
        adapter = Mapped(model, folder / "mapping.jsonl")

        def build(q: Question, evidence: list[SearchResult], cap: int) -> Prompt:
            layout, prompt = self.prepare(q, evidence, cap)
            adapter.bind(layout, prompt.input_prompt)
            return prompt

        set_all_seeds(1234)
        start = perf_counter()
        with Monitor(folder):
            info = Experiment(search, adapter, build).evaluate(source, folder, None)
        info.update(seconds=perf_counter() - start, mode=self.mode, retriever=type(search).__name__)
        self.verify(source, folder)
        (folder / "metrics.json").write_text(json.dumps(info, indent=2) + "\n")


def develop(panel: str) -> None:
    bank, reference = DEV[panel]
    data = Dataset.load(ROOT / bank)
    audit(data.source, ROOT / reference)
    folder = ROOT / ("p21dev" + panel)
    folder.mkdir()
    path = folder / "questions.csv"
    questions = subset(data.questions, "mc", 100)
    write_set(path, questions)
    search = Replay(DATABASE, ROOT / reference / "trace.jsonl", data.source)
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    for mode in MODES:
        Strategy(mode).run(path, folder / mode, search, model)


def screen() -> list[Trial]:
    public = Dataset.load(DATA / "Test.csv")
    if len(public.questions) != 100 or public.labels:
        raise ValueError("Wrong official source")
    audit(public.source, ROOT / "c20official")
    base = Snapshot.load(ROOT / "c20official")
    trials = []
    for mode in MODES:
        strategy = Strategy(mode)
        total = 0
        for q, s in zip(public.questions, base, strict=True):
            if q.id != s.key:
                raise ValueError("Input drift")
            total += strategy.prepare(q, hits(s), 4096)[1].n_tokens
        counts = []
        for panel, (bank, _) in DEV.items():
            folder = ROOT / ("p21dev" + panel)
            data = Dataset.load(ROOT / bank)
            questions = subset(data.questions, "mc", 100)
            if Dataset.load(folder / "questions.csv").questions != questions:
                raise ValueError("Development input drift")
            strategy.verify(folder / "questions.csv", folder / mode)
            counts.append(
                sum(row.answer == data.labels[row.key] for row in Snapshot.load(folder / mode))
            )
        trials.append(Trial(mode, counts[0], counts[1], total))
    return trials


def locked() -> Strategy:
    obj = json.loads((ROOT / "p21choice.json").read_text())
    trials = [Trial(**x) for x in obj["trials"]]
    if {t.mode for t in trials} != set(MODES) or choose(trials).mode != obj["mode"]:
        raise ValueError("Selection drift")
    return Strategy(str(obj["mode"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=[*DEV, "select"])
    task = parser.parse_args().task
    if task == "select":
        trials = screen()
        with (ROOT / "p21choice.json").open("x") as out:
            json.dump(
                {"trials": [asdict(x) for x in trials], "mode": choose(trials).mode}, out, indent=2
            )
        print(locked())
    else:
        develop(task)

import argparse
import json
from dataclasses import asdict

from open_telco_rag.challenge.seed import set_all_seeds

from telco.blend22 import selected as frozen
from telco.control22 import jobs
from telco.cycle20 import load
from telco.diagnose import Dataset
from telco.evidence22 import Search22
from telco.order20 import stability, variations
from telco.policy22 import MODES, Revised, Score, pick
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.run21 import PANELS, live, replay, sources
from telco.runner import DATA
from telco.trial20 import write_set
from telco.trial21 import ROOT


def source(key: str) -> tuple[str, str]:
    if key in ("dev", "blind"):
        job, _ = jobs(key)
        return job.bank, job.name
    if key not in PANELS[1:]:
        raise ValueError("Invalid reference")
    return sources(key)[:2]


def resolve(stats: list[dict[str, str | int]], mode: str) -> Revised:
    trials = [Score(str(x["mode"]), int(x["mc"]), int(x["tf"]), int(x["cost"])) for x in stats]
    if {x.mode for x in trials} != set(MODES) or mode != pick(trials).mode:
        raise ValueError("Invalid lock")
    return Revised(mode)


def locked() -> Revised:
    info = json.loads((ROOT / "p22choice.json").read_text())
    return resolve(info["trials"], info["mode"])


def screen() -> None:
    data = Dataset.load(DATA / "Test.csv")
    if len(data.questions) != 100 or data.labels:
        raise ValueError("Unexpected source")
    search = Search22(replay(data, "p21official"))
    costs = dict.fromkeys(MODES, 0)
    for q in data.questions:
        evidence = search(q.question)
        for tag in MODES:
            costs[tag] += Revised(tag).prepare(q, evidence, 4096)[1].n_tokens
    print(costs)
    with (ROOT / "p22cost.json").open("x") as out:
        json.dump(costs, out)


def develop(model: Meter) -> None:
    bank, control = source("dev")
    data = Dataset.load(ROOT / bank)
    costs = json.loads((ROOT / "p22cost.json").read_text())
    trials = []
    for mode in MODES:
        folder = ROOT / ("p22trial" + mode)
        strategy = Revised(mode)
        strategy.run(data.source, folder, Search22(replay(data, control)), model)
        a = b = 0
        for q, x in zip(data.questions, Snapshot.load(folder), strict=True):
            if x.answer == data.labels[q.id]:
                if q.options:
                    a += 1
                else:
                    b += 1
        trials.append(Score(mode, a, b, costs[mode]))
    best = pick(trials)
    with (ROOT / "p22choice.json").open("x") as out:
        json.dump({"trials": [asdict(x) for x in trials], "mode": best.mode}, out, indent=2)
    print(locked(), trials)


def shift(model: Meter) -> None:
    data = Dataset.load(DATA / "Test.csv")
    qs, base = load(ROOT, "p22official", data)
    search = replay(data, "p22official")
    folder = ROOT / "p22cycle"
    folder.mkdir()
    first = Dataset.load(ROOT / "p19rotation/rotated.csv").questions
    groups = []
    for i, group in enumerate(variations(qs, first)):
        path = folder / f"set{i}.csv"
        write_set(path, group)
        frozen().run(path, folder / str(i), search, model)
        groups.append((group, Snapshot.load(folder / str(i))))
    info = stability(qs, base, groups)
    print(info)
    (folder / "report.json").write_text(json.dumps(info, indent=2) + "\n")


def execute(task: str, model: Meter) -> None:
    if task == "develop":
        develop(model)
    elif task == "cycle":
        shift(model)
    elif task in ("official", "repeat", "reverse"):
        path = ROOT / "p21reverse.csv" if task == "reverse" else DATA / "Test.csv"
        frozen().run(path, ROOT / ("p22" + task), Search22(live()), model)
    else:
        bank, ref = source(task)
        data = Dataset.load(ROOT / bank)
        frozen().run(data.source, ROOT / ("p22" + task), Search22(replay(data, ref)), model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "tasks",
        nargs="+",
        choices=[*PANELS, "screen", "develop", "blind", "repeat", "reverse", "cycle"],
    )
    args = parser.parse_args()
    if args.tasks == ["screen"]:
        screen()
    else:
        set_all_seeds(1234)
        model = Meter.load(DATA / "gemma", "cuda:0")
        for task in args.tasks:
            execute(task, model)

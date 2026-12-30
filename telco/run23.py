import argparse
from pathlib import Path

from open_telco_rag.challenge.seed import set_all_seeds

from telco.control23 import FRESH
from telco.cycle20 import load
from telco.diagnose import Dataset
from telco.evidence22 import Search22
from telco.order20 import variations
from telco.reliability import Meter
from telco.report21 import paths
from telco.run21 import PANELS, live, replay, sources
from telco.runner import DATA
from telco.style22 import rephrase
from telco.trial20 import write_set
from telco.trial21 import ROOT
from telco.trial23 import locked

HISTORY = (*PANELS[1:], "blind", "logic")
CONTROLS = ("18a", "20c", "21", "22")
NAMES = (*CONTROLS, "23")


def panels(key: str) -> tuple[str, dict[str, Path]]:
    if key in FRESH:
        bank = "p23bank/" + key
        before = {k: ROOT / ("p23" + key + k) for k in CONTROLS}
    elif key in ("blind", "logic"):
        bank = "p22bank/blind" if key == "blind" else "p22logicbank"
        before = {k: ROOT / ("p22" + key + k) for k in CONTROLS[:-1]}
        before["22"] = ROOT / ("p22" + key)
    elif key in PANELS[1:]:
        bank = sources(key)[0]
        before = {**paths(key), "22": ROOT / ("p22" + key)}
    else:
        raise ValueError("Invalid panel")
    return bank, {**before, "23": ROOT / ("p23" + key)}


def cycle(model: Meter) -> None:
    data = Dataset.load(DATA / "Test.csv")
    qs, _ = load(ROOT, "p23official", data)
    search = replay(data, "p23official")
    folder = ROOT / "p23cycle"
    folder.mkdir()
    first = Dataset.load(ROOT / "p19rotation/rotated.csv").questions
    for i, group in enumerate(variations(qs, first)):
        path = folder / f"set{i}.csv"
        write_set(path, group)
        locked().run(path, folder / str(i), search, model)


def style(model: Meter) -> None:
    bank, folders = panels("blind")
    data = Dataset.load(ROOT / bank)
    questions = [rephrase(q) for q in data.questions]
    src = ROOT / "p22style21.csv"
    if Dataset.load(src).questions != questions:
        raise ValueError("Different wording")
    search = replay(data, folders["23"].name)
    search.ids = {
        r.question: search.ids[q.question]
        for q, r in zip(data.questions, questions, strict=True)
    }
    locked().run(src, ROOT / "p23style", search, model)


def execute(key: str, model: Meter) -> None:
    if key == "cycle":
        cycle(model)
    elif key == "style":
        style(model)
    elif key in ("official", "repeat", "reverse"):
        src = ROOT / "p21reverse.csv" if key == "reverse" else DATA / "Test.csv"
        locked().run(src, ROOT / ("p23" + key), Search22(live()), model)
    else:
        bank, paths = panels(key)
        data = Dataset.load(ROOT / bank)
        search = Search22(replay(data, paths["18a"].name))
        locked().run(data.source, paths["23"], search, model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "keys",
        nargs="+",
        choices=[*FRESH, *HISTORY, "official", "repeat", "cycle", "reverse", "style"],
    )
    args = parser.parse_args()
    set_all_seeds(1234)
    meter = Meter.load(DATA / "gemma", "cuda:0")
    for key in args.keys:
        print(key, flush=True)
        execute(key, meter)

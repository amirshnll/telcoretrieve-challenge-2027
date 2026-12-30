import argparse
from pathlib import Path

from open_telco_rag.challenge.seed import set_all_seeds

from telco.bank24 import KEYS
from telco.cycle20 import load
from telco.diagnose import Dataset
from telco.evidence22 import Search22
from telco.order20 import variations
from telco.reliability import Meter
from telco.run21 import live, replay
from telco.run24 import HISTORY as OLD
from telco.run24 import NAMES as CONTROLS
from telco.run24 import panels as previous
from telco.runner import DATA
from telco.style22 import rephrase
from telco.trial20 import write_set
from telco.trial21 import ROOT
from telco.trial25 import locked

HISTORY = ("previous_original", "previous_rewrite", *OLD)
NAMES = (*CONTROLS, "25")


def panels(key: str) -> tuple[str, dict[str, Path]]:
    if key in KEYS:
        bank = "p25bank/" + key
        before = {k: ROOT / ("p25" + key + k) for k in CONTROLS}
    elif key in HISTORY:
        bank, before = previous(key.removeprefix("previous_"))
    else:
        raise ValueError("Invalid panel")
    return bank, {**before, "25": ROOT / ("p25" + key)}


def parent(key: str) -> str:
    return panels(key)[1]["23"].name


def cycle(model: Meter) -> None:
    data = Dataset.load(DATA / "Test.csv")
    qs, _ = load(ROOT, "p25official", data)
    search = replay(data, "p25official")
    folder = ROOT / "p25cycle"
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
    locked().run(src, ROOT / "p25style", search, model)


def execute(key: str, model: Meter) -> None:
    if key == "cycle":
        cycle(model)
    elif key == "style":
        style(model)
    elif key in ("official", "repeat", "reverse"):
        src = ROOT / "p21reverse.csv" if key == "reverse" else DATA / "Test.csv"
        locked().run(src, ROOT / ("p25" + key), Search22(live()), model)
    else:
        bank, paths = panels(key)
        data = Dataset.load(ROOT / bank)
        search = replay(data, parent(key))
        locked().run(data.source, paths["25"], search, model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "keys",
        nargs="+",
        choices=[*KEYS, *HISTORY, "official", "repeat", "cycle", "reverse", "style"],
    )
    args = parser.parse_args()
    set_all_seeds(1234)
    meter = Meter.load(DATA / "gemma", "cuda:0")
    for key in args.keys:
        print(key, flush=True)
        execute(key, meter)

import argparse
from pathlib import Path

from open_telco_rag.challenge.seed import set_all_seeds

from telco.adaptive24 import locked
from telco.bank24 import KEYS
from telco.cycle20 import load
from telco.diagnose import Dataset
from telco.evidence22 import Search22
from telco.order20 import variations
from telco.reliability import Meter
from telco.run21 import live, replay
from telco.run23 import HISTORY as OLD
from telco.run23 import NAMES as CONTROLS
from telco.run23 import panels as previous
from telco.runner import DATA
from telco.style22 import rephrase
from telco.trial20 import write_set
from telco.trial21 import ROOT

HISTORY = ("fresh", "alternate", *("legacy" if k == "rewrite" else k for k in OLD))
NAMES = (*CONTROLS, "24")


def panels(key: str) -> tuple[str, dict[str, Path]]:
    if key in KEYS:
        bank = "p24bank/" + key
        before = {k: ROOT / ("p24" + key + k) for k in CONTROLS}
    elif key in HISTORY:
        bank, before = previous("rewrite" if key == "legacy" else key)
    else:
        raise ValueError("Invalid panel")
    return bank, {**before, "24": ROOT / ("p24" + key)}


def cycle(model: Meter) -> None:
    data = Dataset.load(DATA / "Test.csv")
    qs, _ = load(ROOT, "p24official", data)
    search = replay(data, "p24official")
    folder = ROOT / "p24cycle"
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
    search = replay(data, folders["24"].name)
    search.ids = {
        r.question: search.ids[q.question]
        for q, r in zip(data.questions, questions, strict=True)
    }
    locked().run(src, ROOT / "p24style", search, model)


def execute(key: str, model: Meter) -> None:
    if key == "cycle":
        cycle(model)
    elif key == "style":
        style(model)
    elif key in ("official", "repeat", "reverse"):
        src = ROOT / "p21reverse.csv" if key == "reverse" else DATA / "Test.csv"
        locked().run(src, ROOT / ("p24" + key), Search22(live()), model)
    else:
        bank, paths = panels(key)
        data = Dataset.load(ROOT / bank)
        search = replay(data, paths["23"].name)
        locked().run(data.source, paths["24"], search, model)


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

import argparse
from pathlib import Path

from open_telco_rag.challenge.seed import set_all_seeds

from telco.bank24 import KEYS
from telco.cycle20 import load
from telco.diagnose import Dataset
from telco.order20 import variations
from telco.reliability import Meter
from telco.run21 import replay
from telco.run25 import NAMES as CONTROLS
from telco.run25 import panels as previous
from telco.runner import DATA
from telco.search26 import Engine, Search
from telco.trial20 import write_set
from telco.trial21 import ROOT
from telco.trial25 import locked
from telco.trial26 import locked as selected

HISTORY = ("previous_original", "previous_rewrite")
NAMES = (*CONTROLS, "26")


def panels(key: str) -> tuple[str, dict[str, Path]]:
    if key in KEYS:
        bank = "p26bank/" + key
        before = {k: ROOT / ("p26" + key + k) for k in CONTROLS}
    elif key in HISTORY:
        bank, before = previous(key.removeprefix("previous_"))
    else:
        raise ValueError("Invalid panel")
    return bank, {**before, "26": ROOT / ("p26" + key)}


def cycle(model: Meter) -> None:
    data = Dataset.load(DATA / "Test.csv")
    qs, _ = load(ROOT, "p26official", data)
    search = replay(data, "p26official")
    folder = ROOT / "p26cycle"
    folder.mkdir()
    first = Dataset.load(ROOT / "p19rotation/rotated.csv").questions
    for i, group in enumerate(variations(qs, first)):
        path = folder / f"set{i}.csv"
        write_set(path, group)
        locked().run(path, folder / str(i), search, model)


def execute(key: str, model: Meter, engine: Engine) -> None:
    if key == "cycle":
        cycle(model)
        return
    if key in ("official", "repeat", "reverse"):
        src = ROOT / "p21reverse.csv" if key == "reverse" else DATA / "Test.csv"
    else:
        bank, _ = panels(key)
        src = Dataset.load(ROOT / bank).source
    path = ROOT / ("p26" + key)
    log = path.with_suffix(".search.jsonl")
    if path.exists() or log.exists():
        raise FileExistsError(path)
    locked().run(src, path, Search(engine, selected(), log), model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "keys",
        nargs="+",
        choices=[*KEYS, *HISTORY, "official", "repeat", "cycle", "reverse"],
    )
    args = parser.parse_args()
    set_all_seeds(1234)
    meter = Meter.load(DATA / "gemma", "cuda:0")
    engine = Engine()
    for key in args.keys:
        print(key, flush=True)
        execute(key, meter, engine)

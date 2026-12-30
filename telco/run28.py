import argparse
from pathlib import Path

from open_telco_rag.challenge.seed import set_all_seeds

from telco.bank24 import KEYS
from telco.cycle20 import load
from telco.diagnose import Dataset
from telco.order20 import variations
from telco.reliability import Meter
from telco.run21 import replay
from telco.run27 import NAMES as CONTROLS
from telco.run27 import live
from telco.run27 import panels as previous
from telco.runner import DATA
from telco.search26 import Engine
from telco.trial20 import write_set
from telco.trial21 import ROOT
from telco.trial28 import locked

HISTORY = (
    "previous_original",
    "previous_rewrite",
    "older_original",
    "older_rewrite",
    "earliest_original",
    "earliest_rewrite",
)
NAMES = (*CONTROLS, "28")


def panels(key: str) -> tuple[str, dict[str, Path]]:
    if key in KEYS:
        bank = "p28bank/" + key
        before = {k: ROOT / ("p28" + key + k) for k in CONTROLS}
    elif key in HISTORY:
        bank, before = previous(
            key.removeprefix("previous_")
            .replace("older_", "previous_")
            .replace("earliest_", "older_")
        )
    else:
        raise ValueError("Invalid panel")
    return bank, {**before, "28": ROOT / ("p28" + key)}


def cycle(model: Meter) -> None:
    data = Dataset.load(DATA / "Test.csv")
    qs, _ = load(ROOT, "p28official", data)
    search = replay(data, "p28official")
    folder = ROOT / "p28cycle"
    folder.mkdir()
    first = Dataset.load(ROOT / "p19rotation/rotated.csv").questions
    for i, group in enumerate(variations(qs, first)):
        path = folder / f"set{i}.csv"
        write_set(path, group)
        locked().run(path, folder / str(i), search, model)


def execute(key: str, model: Meter, engine: Engine | None) -> None:
    if key == "cycle":
        cycle(model)
        return
    path = ROOT / ("p28" + key)
    log = path.with_suffix(".search.jsonl")
    if path.exists() or log.exists():
        raise FileExistsError(path)
    if key in ("official", "repeat", "reverse"):
        if engine is None:
            raise ValueError("Missing live engine")
        src = ROOT / "p21reverse.csv" if key == "reverse" else DATA / "Test.csv"
        locked().run(src, path, live(engine, log), model)
        return
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    locked().run(data.source, path, replay(data, folders["27"].name), model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "keys", nargs="+", choices=[*KEYS, *HISTORY, "official", "repeat", "cycle", "reverse"]
    )
    args = parser.parse_args()
    set_all_seeds(1234)
    meter = Meter.load(DATA / "gemma", "cuda:0")
    engine = Engine() if {"official", "repeat", "reverse"}.intersection(args.keys) else None
    for key in args.keys:
        print(key, flush=True)
        execute(key, meter, engine)

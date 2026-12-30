import argparse
from pathlib import Path

from open_telco_rag.challenge.seed import set_all_seeds

from telco.bank24 import KEYS
from telco.cycle20 import load
from telco.diagnose import Dataset
from telco.order20 import variations
from telco.refit28 import locked
from telco.reliability import Meter
from telco.run21 import replay
from telco.run27 import live
from telco.run28 import HISTORY, panels
from telco.runner import DATA
from telco.search26 import Engine
from telco.selective28 import MODES, Selective
from telco.trial20 import write_set
from telco.trial21 import ROOT


def names() -> tuple[str, ...]:
    return (*KEYS, *HISTORY, "official", "repeat", "reverse")


def inputs(key: str) -> tuple[Path, str]:
    if key in ("official", "repeat", "reverse"):
        src = ROOT / "p21reverse.csv" if key == "reverse" else DATA / "Test.csv"
        return src, "p28" + key
    bank, folders = panels(key)
    return ROOT / bank, folders["27"].name


def variant(mode: str) -> str:
    if mode not in MODES:
        raise ValueError("Invalid mode")
    return "structured" if mode == "base" else mode


def candidate() -> Selective:
    return Selective(variant(locked().mode))


def cycle(model: Meter) -> None:
    data = Dataset.load(DATA / "Test.csv")
    qs, _ = load(ROOT, "p28sofficial", data)
    search = replay(data, "p28sofficial")
    folder = ROOT / "p28scycle"
    folder.mkdir()
    first = Dataset.load(ROOT / "p19rotation/rotated.csv").questions
    for i, group in enumerate(variations(qs, first)):
        path = folder / f"set{i}.csv"
        write_set(path, group)
        candidate().run(path, folder / str(i), search, model)


def execute(key: str, model: Meter) -> None:
    if key == "cycle":
        cycle(model)
        return
    if key == "live":
        if locked().mode == "base":
            raise ValueError("Development gate blocked this variant")
        path = ROOT / "p28slive"
        log = path.with_suffix(".search.jsonl")
        if path.exists() or log.exists():
            raise FileExistsError(path)
        candidate().run(DATA / "Test.csv", path, live(Engine(), log), model)
        return
    source, control = inputs(key)
    data = Dataset.load(source)
    candidate().run(data.source, ROOT / ("p28s" + key), replay(data, control), model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="+", choices=[*names(), "cycle", "live"])
    args = parser.parse_args()
    set_all_seeds(1234)
    meter = Meter.load(DATA / "gemma", "cuda:0")
    for key in args.keys:
        print(key, flush=True)
        execute(key, meter)

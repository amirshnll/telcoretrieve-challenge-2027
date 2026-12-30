import argparse
from pathlib import Path

from open_telco_rag.challenge.seed import set_all_seeds

from telco.bank24 import KEYS
from telco.cycle20 import load
from telco.diagnose import DATABASE, Dataset
from telco.evidence11 import SplitSearch
from telco.evidence16 import Search as Assisted
from telco.evidence22 import Search22
from telco.fusion27 import Fusion
from telco.order20 import variations
from telco.policy27 import Policy
from telco.ranking import Profile
from telco.reliability import Meter
from telco.run21 import replay
from telco.run26 import NAMES as CONTROLS
from telco.run26 import panels as previous
from telco.runner import DATA
from telco.search26 import Engine, Search
from telco.seventeen import Search as Extend
from telco.trial20 import write_set
from telco.trial21 import ROOT
from telco.trial26 import locked as selected
from telco.trial27 import locked

HISTORY = ("previous_original", "previous_rewrite", "older_original", "older_rewrite")
NAMES = (*CONTROLS, "27")


def panels(key: str) -> tuple[str, dict[str, Path]]:
    if key in KEYS:
        bank = "p27bank/" + key
        before = {k: ROOT / ("p27" + key + k) for k in CONTROLS}
    elif key in HISTORY:
        bank, before = previous(key.removeprefix("previous_").replace("older_", "previous_"))
    else:
        raise ValueError("Invalid panel")
    return bank, {**before, "27": ROOT / ("p27" + key)}


def cycle(model: Meter) -> None:
    data = Dataset.load(DATA / "Test.csv")
    qs, _ = load(ROOT, "p27official", data)
    search = replay(data, "p27official")
    folder = ROOT / "p27cycle"
    folder.mkdir()
    first = Dataset.load(ROOT / "p19rotation/rotated.csv").questions
    for i, group in enumerate(variations(qs, first)):
        path = folder / f"set{i}.csv"
        write_set(path, group)
        locked().run(path, folder / str(i), search, model)


def live(engine: Engine, log: Path) -> Fusion:
    profile = Profile.load(Path("benchmarks/tuning/profile.json"))
    base = SplitSearch(engine.base, DATABASE, profile)
    parent = Search22(Extend(Assisted(base), DATABASE))
    return Fusion(parent, Search(engine, selected(), log))


def recorded(key: str) -> Fusion:
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    return Fusion(replay(data, folders["25"].name), replay(data, folders["26"].name))


def execute(key: str, model: Meter, engine: Engine | None) -> None:
    if key == "cycle":
        cycle(model)
        return
    path = ROOT / ("p27" + key)
    log = path.with_suffix(".search.jsonl")
    if path.exists() or log.exists():
        raise FileExistsError(path)
    if key in ("official", "repeat", "reverse"):
        if engine is None:
            raise ValueError("Missing live engine")
        src = ROOT / "p21reverse.csv" if key == "reverse" else DATA / "Test.csv"
        locked().run(src, path, live(engine, log), model)
        return
    bank, _ = panels(key)
    data = Dataset.load(ROOT / bank)
    search = recorded(key)
    policy = locked()
    policy.run(data.source, path, search, model)
    if key in KEYS and policy.mode != "fusion":
        Policy("fusion").run(
            data.source, ROOT / ("p27fusion" + key), replay(data, path.name), model
        )
        policy.run(data.source, ROOT / ("p27prompt" + key), search.parent, model)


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

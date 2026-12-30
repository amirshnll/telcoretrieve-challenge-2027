import argparse
from pathlib import Path

from open_telco_rag.challenge.seed import set_all_seeds

from telco.bank24 import KEYS
from telco.diagnose import Dataset
from telco.order27 import save
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.run21 import replay
from telco.run27 import HISTORY, panels
from telco.runner import DATA
from telco.specialist27 import locked
from telco.trial21 import ROOT


def sources(key: str) -> tuple[Path, Path, Path]:
    bank, folders = panels(key)
    return ROOT / bank, folders["27"], ROOT / ("p27s" + key)


def consistent(x: Snapshot, y: Snapshot) -> bool:
    if x.key != y.key or x.ids != y.ids or x.texts != y.texts:
        raise ValueError("Retrieval or input changed")
    if x.prompt == y.prompt and x.answer != y.answer:
        raise ValueError("Inconsistent generation")
    return x.prompt != y.prompt


def run(key: str, model: Meter) -> None:
    src, base, target = sources(key)
    data = Dataset.load(src)
    policy = locked()
    policy.run(data.source, target, replay(data, base.name), model)
    for x, y in zip(Snapshot.load(base), Snapshot.load(target), strict=True):
        consistent(x, y)
    if key in KEYS:
        parent = panels(key)[1]["25"]
        control = ROOT / ("p27solo" + key)
        policy.run(data.source, control, replay(data, parent.name), model)
        for x, y in zip(Snapshot.load(parent), Snapshot.load(control), strict=True):
            consistent(x, y)


def verify_public() -> None:
    policy = locked()
    result: dict[str, int] = {}
    for key in ("official", "repeat", "reverse"):
        src = ROOT / "p21reverse.csv" if key == "reverse" else DATA / "Test.csv"
        folder = ROOT / ("p27" + key)
        policy.verify(src, folder)
        result[key] = len(Snapshot.load(folder))
    folder = ROOT / "p27cycle"
    for i in range(4):
        policy.verify(folder / f"set{i}.csv", folder / str(i))
        result[f"cycle{i}"] = len(Snapshot.load(folder / str(i)))
    save("specialist_equivalence", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="+", choices=[*KEYS, *HISTORY, "public"])
    keys = parser.parse_args().keys
    set_all_seeds(1234)
    if keys == ["public"]:
        verify_public()
    else:
        meter = Meter.load(DATA / "gemma", "cuda:0")
        for key in keys:
            print(key, flush=True)
            run(key, meter)

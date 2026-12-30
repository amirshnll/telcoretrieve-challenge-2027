import argparse

from open_telco_rag.challenge.seed import set_all_seeds

from telco.blend22 import selected
from telco.candidate19 import Candidate
from telco.diagnose import Dataset
from telco.evidence22 import Search22
from telco.reliability import Meter
from telco.run21 import replay
from telco.runner import DATA
from telco.runner15 import Run
from telco.support20 import Support
from telco.trial21 import ROOT, locked
from telco.verify20 import Origin

FRESH = ("fresh", "alternate")


def plans(key: str) -> tuple[Run, Run]:
    if key not in FRESH:
        raise ValueError("Invalid panel")
    bank = "p23bank/" + key
    prefix = "p23" + key
    a = Run(bank, "", prefix + "18a", "align")
    return a, Run(bank, a.name, prefix + "20c", "26")


def control(key: str) -> None:
    a, b = plans(key)
    set_all_seeds(1234)
    data = Dataset.load(ROOT / a.bank)
    if len(data.labels) != 200:
        raise ValueError("Invalid sample")
    model = Meter.load(DATA / "gemma", "cuda:0")
    Candidate(ROOT, Origin(a.mode)).evaluate(a, model)
    Candidate(ROOT, Support(b.mode)).evaluate(b, model)
    search = replay(data, a.name)
    prefix = "p23" + key
    locked().run(data.source, ROOT / (prefix + "21"), search, model)
    selected().run(data.source, ROOT / (prefix + "22"), Search22(search), model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=FRESH)
    control(parser.parse_args().key)

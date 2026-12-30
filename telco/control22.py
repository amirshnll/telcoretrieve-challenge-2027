import argparse

from open_telco_rag.challenge.seed import set_all_seeds

from telco.candidate19 import Candidate
from telco.diagnose import Dataset
from telco.reliability import Meter
from telco.run21 import replay
from telco.runner import DATA
from telco.runner15 import Run
from telco.support20 import Support
from telco.trial21 import ROOT, locked
from telco.verify20 import Origin


def jobs(key: str) -> tuple[Run, Run]:
    if key not in ("dev", "blind"):
        raise ValueError("Invalid group")
    name = "p22" + key
    first = Run("p22bank/" + key, "", name + "18a", "align")
    return first, Run(first.bank, first.name, name + "20c", "26")


def controls(key: str) -> None:
    a, b = jobs(key)
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    Candidate(ROOT, Origin(a.mode)).evaluate(a, model)
    Candidate(ROOT, Support(b.mode)).evaluate(b, model)
    data = Dataset.load(ROOT / a.bank)
    locked().run(data.source, ROOT / ("p22" + key + "21"), replay(data, a.name), model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=["dev", "blind"])
    controls(parser.parse_args().key)

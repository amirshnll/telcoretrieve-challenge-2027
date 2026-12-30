import argparse

from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit28 import preservation
from telco.bank24 import KEYS
from telco.compare23 import paired
from telco.compare28 import clustered
from telco.diagnose import Dataset
from telco.order28 import save
from telco.policy28 import MODES, Policy
from telco.reconcile import Snapshot
from telco.reliability import Meter
from telco.review import review
from telco.run21 import replay
from telco.run28 import panels
from telco.runner import DATA
from telco.study19 import summary, values
from telco.trial21 import ROOT
from telco.trial28 import locked
from telco.validation import Result, compare


def diagnostic(mode: str) -> str | None:
    if mode not in MODES:
        raise ValueError("Invalid trial")
    return "compact" if mode != "compact" else None


def compare_scores(a: list[Result], b: list[Result]) -> dict[str, dict[str, int]]:
    compare(a, b)
    info = {}
    for kind in ("mc", "tf"):
        change = compare([r for r in a if r.kind == kind], [r for r in b if r.kind == kind])
        info[kind] = {
            "gained": change.gained,
            "lost": change.lost,
            "tokens_saved": change.old.tokens - change.new.tokens,
        }
    return info


def execute(key: str) -> None:
    mode = diagnostic(locked().mode)
    if mode is None:
        return
    bank, folders = panels(key)
    data = Dataset.load(ROOT / bank)
    set_all_seeds(1234)
    meter = Meter.load(DATA / "gemma", "cuda:0")
    Policy(mode).run(
        data.source, ROOT / ("p28isolated" + key), replay(data, folders["27"].name), meter
    )


def report() -> None:
    base = []
    isolated = []
    info: dict[str, object] = {}
    for key in KEYS:
        bank, folders = panels(key)
        data = Dataset.load(ROOT / bank)
        path = folders["28"] if diagnostic(locked().mode) is None else ROOT / ("p28isolated" + key)
        Policy("compact").verify(data.source, path)
        for q, x, y in zip(
            data.questions, Snapshot.load(folders["27"]), Snapshot.load(path), strict=True
        ):
            preservation(q, x, y, "compact")
        if not (path / "score.json").is_file():
            review(ROOT / bank, path)
        a, b = values(data, folders["27"]), values(data, path)
        base.append(a)
        isolated.append(b)
        info[key] = {**summary(b), "versus_parent": compare_scores(a, b)}
    info["paired"] = paired(*isolated)
    info["family_bootstrap"] = clustered(base[0], base[1], isolated[0], isolated[1])
    save("compact_only", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=[*KEYS, "report"])
    key = parser.parse_args().key
    if key == "report":
        report()
    else:
        execute(key)

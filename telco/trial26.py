import argparse
import json
from dataclasses import asdict, dataclass

from open_telco_rag.challenge.seed import set_all_seeds

from telco.monitor import Monitor
from telco.rank26 import MODES, PROFILES
from telco.search26 import Engine, evaluate
from telco.trial21 import ROOT
from telco.trial23 import development

KEYS = ("dev", "practice")


@dataclass
class Score:
    mode: str
    n: int = 0
    first: int = 0
    five: int = 0
    support: int = 0
    mrr: float = 0.0
    cost: int = 0
    conflicts: int = 0


def choose(panels: dict[str, list[Score]]) -> str:
    if set(panels) != set(KEYS):
        raise ValueError("Missing development split")
    for group in panels.values():
        if tuple(x.mode for x in group) != MODES:
            raise ValueError("Missing ablation")
        for x in group:
            if not (
                x.n == 100
                and 0 <= x.first <= x.mrr <= x.five <= 100
                and 0 <= x.support <= 100
                and 100 <= x.cost <= 1500
            ):
                raise ValueError("Invalid trial")

    def rank(mode: str) -> tuple[float, ...]:
        a, b = (panels[k][MODES.index(mode)] for k in KEYS)
        return (
            min(a.support, b.support),
            a.support + b.support,
            min(a.five, b.five),
            a.five + b.five,
            a.mrr + b.mrr,
            -a.cost - b.cost,
        )

    return max(PROFILES, key=rank)


def run(key: str) -> None:
    data = development(key)
    folder = ROOT / ("p26" + key)
    folder.mkdir()
    scores = [Score(mode) for mode in MODES]
    with Monitor(folder):
        engine = Engine()
        for i, q in enumerate(data.questions, 1):
            rank, values, _ = engine.retrieve(q.question, MODES)
            ref = data.references[q.id]
            for x in scores:
                chosen, info = evaluate(rank, x.mode, values)
                pos = next((j for j, c in enumerate(chosen, 1) if c.doc == ref.doc), 0)
                x.n += 1
                x.first += pos == 1
                x.five += bool(pos)
                x.support += any(ref.contains(c.text) for c in chosen)
                x.mrr += 1 / pos if pos else 0
                x.cost += info.count
                x.conflicts += bool(info.conflicting_docs)
            print(i, len(values), flush=True)
    (folder / "scores.json").write_text(json.dumps([asdict(x) for x in scores], indent=2) + "\n")


def select() -> None:
    raw = {k: json.loads((ROOT / ("p26" + k) / "scores.json").read_text()) for k in KEYS}
    mode = choose({k: [Score(**x) for x in v] for k, v in raw.items()})
    print(mode, flush=True)
    with (ROOT / "p26choice.json").open("x") as out:
        print(json.dumps({"mode": mode, "scores": raw}, indent=2), file=out)


def locked() -> str:
    obj = json.loads((ROOT / "p26choice.json").read_text())
    mode = choose({k: [Score(**x) for x in v] for k, v in obj["scores"].items()})
    if mode != obj["mode"]:
        raise ValueError("Selection drift")
    return mode


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=[*KEYS, "choose"])
    key = parser.parse_args().key
    set_all_seeds(1234)
    if key == "choose":
        select()
    else:
        run(key)

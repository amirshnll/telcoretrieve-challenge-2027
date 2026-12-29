import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from telco.assessment import compare_retrieval
from telco.diagnose import Dataset
from telco.validation import Paired, compare, read


@dataclass(frozen=True)
class Trial:
    bank: str
    control: str
    candidate: str
    count: int


TRIALS = (
    Trial("bank04/dev", "p8cdev", "p9fix300", 300),
    Trial("p8bank3/practice", "p8cprac", "p9fix80", 80),
    Trial("p9set/practice", "p9practice8", "p9fix", 80),
)


def require(trial: Trial, pair: Paired) -> None:
    if (
        pair.old.n != trial.count
        or pair.new.n != trial.count
        or pair.accuracy_pp < 0
        or pair.new.score < pair.old.score
    ):
        raise ValueError(f"Development check failed for {trial.bank}")


def audit(root: Path) -> dict[str, Paired]:
    runs = {}
    for t in TRIALS:
        left, right = root / t.control, root / t.candidate
        bank = Dataset.load(root / t.bank)
        compare_retrieval(left / "trace.jsonl", right / "trace.jsonl")
        paired = compare(read(bank, left), read(bank, right))
        require(t, paired)
        runs[t.bank] = paired
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    pairs = audit(args.root)
    with args.out.open("x") as stream:
        print(json.dumps(pairs, default=asdict, indent=2), file=stream)
    for name, p in pairs.items():
        print(name, p.old.correct, p.new.correct, p.old.score, p.new.score)

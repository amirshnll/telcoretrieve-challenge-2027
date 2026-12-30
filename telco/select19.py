import json
from dataclasses import asdict
from pathlib import Path

from telco.diagnose import Dataset
from telco.guard19 import advanced, policy
from telco.nineteen import MODES
from telco.reconcile import Snapshot
from telco.runner19 import DEV, experiments
from telco.validation import Result, compare, describe, read
from telco.verify19 import Option, choose, estimate, inspect


def evaluate_option(mode: str, groups: list[list[Result]], public: int) -> Option:
    if (
        mode not in MODES + advanced
        or len(groups) != 2
        or any(len(g) != 200 or sum(x.kind == "tf" for x in g) != 100 for g in groups)
    ):
        raise ValueError("Invalid trial")
    counts = [sum(x.correct for x in group) for group in groups]
    return Option(
        mode,
        sum(counts),
        min(counts),
        sum(x.correct and x.kind == "tf" for g in groups for x in g),
        public,
        sum(x.tokens for g in groups for x in g),
    )


def freeze(root: Path, options: list[Option], results: dict[str, object]) -> str:
    mode = choose(options)
    obj = {
        "mode": mode,
        "options": [asdict(x) for x in options],
        "results": results,
        "selection": "Public <10000, then correct, floor, TF, lower dev and public cost.",
        "acceptance": [
            "mean public tokens strictly below 100",
            "no accuracy drop against either control in both wordings",
            "no paired robustness loss against 18a",
            "no aggregate historical loss against 18a",
            "identical fresh and replay output hashes",
        ],
    }
    with (root / "p19choice.json").open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    return mode


def decide(root: Path) -> None:
    public = Dataset.load(root.parent / "data/Test.csv")
    ss = Snapshot.load(root / "a18public")
    options = []
    results: dict[str, object] = {}
    for mode in MODES + advanced:
        strategy = policy(mode)
        cost = estimate(public, ss, strategy)
        groups = []
        evidence = []
        for i, (bank, base) in enumerate(DEV):
            data = Dataset.load(root / bank)
            name = (("one", "two") if mode in MODES else ("three", "four"))[i]
            run = next(r for r in experiments(name, mode) if r.mode == mode)
            info = inspect(root, run, data, strategy)
            group = read(data, root / run.name)
            pair = compare(read(data, root / base), group)
            groups.append(group)
            evidence.append(
                {
                    "run": info,
                    "change": asdict(pair),
                    "formats": {
                        k: asdict(describe([x for x in group if x.kind == k])) for k in ("mc", "tf")
                    },
                }
            )
        option = evaluate_option(mode, groups, cost["tokens"])
        print(option, flush=True)
        options.append(option)
        results[mode] = {"budget": cost, "evidence": evidence}
    print(freeze(root, options, results))


if __name__ == "__main__":
    decide(Path("../runs"))

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit15 import rows
from telco.audit16 import check_stems
from telco.audit17 import check_balance, extras
from telco.bank12 import separate
from telco.bank17 import verify_source
from telco.bank18 import history, validate_mix, verify_corpus
from telco.diagnose import Dataset
from telco.fields18 import Expanded, ExpandedBank
from telco.language17 import verify
from telco.reliability import Meter
from telco.runner import DATA
from telco.runner15 import Run
from telco.runner16 import evaluate as anchor
from telco.runner18 import evaluate, plans
from telco.synthesis import Fact
from telco.verify16 import write
from telco.verify18 import fresh

PLAN = {
    "seed": 180429,
    "mode": "align",
    "comparison": ["16", "17s"],
    "question_count": 200,
    "paired_rewrites": 200,
    "criteria": [
        "both accuracies above 90 percent",
        "primary lower score bounds positive",
        "neither format regresses on primary",
        "no loss of paired robustness",
    ],
}


def reserve(folder: Path) -> None:
    with (folder / "policy.json").open("x") as f:
        json.dump(PLAN, f, indent=2)


def check_policy(folder: Path) -> None:
    if json.loads((folder / "policy.json").read_text()) != PLAN:
        raise ValueError("Changed plan")


def validate_prior(old: set[Fact], items: list[Fact], prior: list[int]) -> None:
    separate(items, set(), old)
    counts = Counter(x.family for x in old)
    if [counts[x.family] for x in items] != prior:
        raise ValueError("Changed exposure")


def build(root: Path, folder: Path) -> None:
    dev, old = history(root)
    old.update(i.fact for i in rows(root / "p18blind"))
    old.update(x for x in extras(root / "p18blind") if x)
    db = Expanded(old, dev)
    db.scan()
    bank = ExpandedBank(db)
    bank.rng = Random(180429)
    bank.fresh()
    for i, k in enumerate(("quantity", "field", "actor")):
        bank.singles(k, i)
        print(k, len(bank.cases))
    bank.doubles()
    with TemporaryDirectory(dir=root.parent) as tmp:
        bank.save(Path(tmp))
        left, right = Path(tmp) / "p17blind", Path(tmp) / "p17rewrite"
        for field in ("extras", "prior", "strata"):
            if (left / (field + ".json")).read_bytes() != (right / (field + ".json")).read_bytes():
                raise ValueError("Changed metadata")
        a, b = rows(left), rows(right)
        extra = extras(left)
        prior = json.loads((left / "prior.json").read_text())
        topics = json.loads((left / "strata.json").read_text())
        validate_prior(old, [x.fact for x in a], prior)
        for group in (a, b):
            sizes = [len(x.options) for x in group]
            validate_mix(topics, sizes)
            check_balance(sizes, [x.answer for x in group if not x.options])
        for x, y, z, k in zip(a, b, extra, topics, strict=True):
            if k != ("dual" if z else x.fact.kind):
                raise ValueError("Invalid group")
            if k == "reference":
                verify_source(x, y)
            else:
                verify(x, y, z)
        blocked = [
            q.question
            for path in ("p17blind", "p17rewrite", "p18blind", "p18rewrite", "../data/Test.csv")
            for q in Dataset.load(root / path).questions
        ]
        check_stems([x.question for x in a], [x.question for x in b], blocked)
        facts = [x.fact for x in a] + [f for f in extra if f]
        if len(facts) != 240:
            raise ValueError("Source count")
        separate(facts, dev, old)
        verify_corpus(facts)
        for path, name in ((left, "p18blind"), (right, "p18rewrite")):
            path.rename(folder / name)


def run(folder: Path, name: str) -> None:
    check_policy(folder)
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    first, second = plans(name, "align")
    anchor(folder, Run(first.bank, "", first.old, "anchor"), model)
    evaluate(folder, first, model)
    evaluate(folder, second, model)


if __name__ == "__main__":
    root = Path("../runs")
    folder = root / "p18confirm"
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["build", "main", "alt", "verify-main", "verify-alt"])
    task = parser.parse_args().task
    if task == "build":
        folder.mkdir()
        reserve(folder)
        build(root, folder)
    elif task.startswith("verify-"):
        check_policy(folder)
        name = task.removeprefix("verify-")
        out = folder / "p18checks"
        out.mkdir(exist_ok=True)
        write(out, name, fresh(folder, name, "align"))
    else:
        run(folder, task)

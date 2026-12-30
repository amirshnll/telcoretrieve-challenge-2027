import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from telco.audit15 import rows
from telco.audit17 import check_balance, extras
from telco.bank12 import separate
from telco.bank17 import Case
from telco.bank18 import history, verify_corpus
from telco.bank19 import TOPICS, check_mix, extract_claim, reword
from telco.diagnose import Dataset
from telco.fields18 import Expanded, ExpandedBank
from telco.language14 import parse, profile
from telco.language17 import suffix, variation
from telco.synthesis import Item, export


def remap(opts: dict[str, str], n: int) -> dict[str, str]:
    if len(set(opts.values())) != len(opts) or not 0 < n < len(opts):
        raise ValueError("Invalid rotation")
    vals = list(opts.values())
    return dict(zip(opts, vals[n:] + vals[:n], strict=True))


def check_question(x: Item) -> None:
    if not x.question.endswith(suffix(x.fact)) or len(parse(x.question).stem) < 12:
        raise ValueError("Missing context")


def external(c: Case, index: int) -> Item:
    reword(c, index)
    a = c.a
    f = a.fact
    s = variation(f.stem.rstrip("."))
    v = extract_claim(a)
    if f.kind == "actor":
        text = (
            f"Which of the following entities is required to {s}?"
            if not v
            else f"The entity required to {s} is the {v}."
        )
    elif f.kind == "field":
        key, col = re.findall('"([^"]+)"', f.stem)
        text = (
            f"What value does the table assign to {key} under the heading {col}?"
            if not v
            else f"In the relevant table, the {col} value corresponding to {key} is {v}."
        )
    elif f.kind == "quantity":
        u = s.replace("____", v or "which of the following values")
        text = f"{u}?" if not v else f"The following holds under the specified conditions: {u}."
    elif f.kind == "reference":
        text = (
            f'Which 3GPP document is listed in the references as "{f.stem}"?'
            if not v
            else f'The bibliography lists {v} under the title "{f.stem}".'
        )
    else:
        text = (
            f"Which of the following terms best fits this definition: {s}?"
            if not v
            else f"In the terminology of the specification, {v} denotes {s}."
        )
    item = replace(a, question=text + suffix(f))
    check_question(item)
    return item


def frequent(counts: Counter[str]) -> Counter[str]:
    return Counter({k: v for k, v in counts.items() if v > 2})


def build(root: Path) -> None:
    dev, old = history(root)
    for name in ("p18blind", "p18confirm/p18blind", "p19/p18blind"):
        old.update(x.fact for x in rows(root / name))
        old.update(x for x in extras(root / name) if x)
    db = Expanded(old, dev)
    db.scan()
    bank = ExpandedBank(db)
    bank.rng = Random(190503)
    prior = bank.counts
    bank.counts = frequent(prior)
    bank.fresh()
    bank.counts = prior
    for i, k in enumerate(TOPICS[:-1]):
        bank.singles(k, i)
        print(k, len(bank.cases))
    bank.rng.shuffle(bank.cases)
    all_items = [external(c, i) for i, c in enumerate(bank.cases)]
    facts = [x.fact for x in all_items]
    check_mix([x.kind for x in facts])
    check_balance(
        [len(x.options) for x in all_items], [x.answer for x in all_items if not x.options]
    )
    separate(facts, dev, old)
    blocked = {
        parse(q.question).stem.casefold()
        for name in (
            "../data/Test.csv",
            "p19/p18blind",
            "p19/p18rewrite",
            "p18blind",
            "p18rewrite",
            "p18confirm/p18blind",
            "p18confirm/p18rewrite",
        )
        for q in Dataset.load(root / name).questions
    }
    stems = {parse(x.question).stem.casefold() for x in all_items}
    if len(stems) != 200 or stems & blocked:
        raise ValueError("Overlapping samples")
    verify_corpus(facts)
    with TemporaryDirectory(dir=root.parent) as tmp:
        folder = Path(tmp) / "p19transfer"
        export(folder, all_items)
        if rows(folder) != all_items:
            raise ValueError("Label drift")
        info = profile(Dataset.load(folder).questions)
        info.update(
            new_families=sum(not prior[f.family] for f in facts),
            prior=len(old),
            families=len({f.family for f in facts}),
            seed=190503,
        )
        (folder / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        folder.rename(root / "p19transfer")
        print(info)


if __name__ == "__main__":
    build(Path("../runs"))

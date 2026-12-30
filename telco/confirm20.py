import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from telco.audit15 import rows
from telco.audit17 import check_balance, extras
from telco.bank12 import separate
from telco.bank15 import assertion, construct
from telco.bank17 import Case
from telco.bank18 import history, verify_corpus
from telco.bank19 import TOPICS, reword
from telco.bank20 import OPPOSITE, PREVIOUS, check_pair, disjoint
from telco.diagnose import Dataset
from telco.fields18 import Expanded, ExpandedBank
from telco.language14 import parse, profile
from telco.language17 import phrases, plan, suffix, verify
from telco.meaning import VALUE
from telco.synthesis import Item, export
from telco.transfer19 import frequent


def measurable(stem: str, value: str, n: int) -> bool:
    m = VALUE.fullmatch(value)
    return bool(
        m
        and len(value.split()) == 2
        and Decimal(m[1]) > 0
        and stem.count("____") == 1
        and not any(x in stem for x in ("@", "/", "____-"))
        and len(stem.split()) <= 32
        and (not n or stem.rstrip(".").endswith("____"))
    )


def quantities(bank: ExpandedBank) -> None:
    group = sorted([p for p in plan(0, bank.rng) if p[0]], key=lambda p: p[0])
    pool = bank.db.pool["quantity"]
    bank.rng.shuffle(pool)
    pool.sort(key=lambda x: bank.counts[x.fact.family])
    for limit in (1, 2, 4, 8):
        for x in pool:
            if not group:
                return
            n, key = group[-1]
            f = x.fact
            if (
                bank.used.count[f.family] >= limit
                or not measurable(f.stem, f.value, n)
                or not bank.unique(f)
            ):
                continue
            try:
                row, _ = construct(x, [], n, key, False, 0, bank.rng)
                val = "" if n else assertion(row)
                a, b = phrases(f, bool(n), 0)
                left = Item(f, a.replace("@", val) + suffix(f), row.options, key)
                right = Item(f, b.replace("@", val) + suffix(f), row.options, key)
                verify(left, right, None)
            except ValueError:
                continue
            bank.cases.append(Case(left, right, "quantity"))
            bank.used.add(left, "quantity")
            group.pop()
    if group:
        raise ValueError(f"Native quantity shortfall {len(group)}")


SEED = 200507


def change(t: Item, i: int) -> Item:
    if t.options or t.answer not in OPPOSITE or not t.question.endswith(suffix(t.fact)):
        raise ValueError("Invalid assertion")
    start = ("It is false that ", "It is incorrect to say that ")[i % 2]
    x = replace(t, question=start + t.question, answer=OPPOSITE[t.answer])
    check_pair(t, x)
    return x


def select_negated(items: list[Item]) -> set[int]:
    rng = Random(SEED)
    mask = set()
    for topic in TOPICS:
        for answer in OPPOSITE:
            eligible = [
                i
                for i, t in enumerate(items)
                if t.fact.kind == topic and t.answer == answer and not t.options
            ]
            if len(eligible) not in (0, 10, 20):
                raise ValueError("Class imbalance")
            mask.update(rng.sample(eligible, len(eligible) // 2))
    if len(mask) != 50 or sum(items[i].answer == "TRUE" for i in mask) != 25:
        raise ValueError("Wrong sample count")
    return mask


def build(root: Path) -> None:
    dev, old = history(root)
    previous = (*PREVIOUS, "p20bank/primary")
    for name in previous:
        old.update(x.fact for x in rows(root / name))
        if (root / name / "extras.json").exists():
            old.update(x for x in extras(root / name) if x)
    db = Expanded(old, dev)
    db.scan()
    bank = ExpandedBank(db)
    bank.rng = Random(SEED)
    prior = bank.counts
    bank.counts = frequent(prior)
    bank.fresh()
    bank.fresh()
    bank.cases = bank.cases[:40] + [c for c in bank.cases[40:] if not c.a.options]
    bank.counts = prior
    for i, k in enumerate(TOPICS[:-1]):
        if k == "quantity":
            quantities(bank)
        else:
            bank.singles(k, i)
        print(k, len(bank.cases), flush=True)
    bank.rng.shuffle(bank.cases)
    base = []
    for i, c in enumerate(bank.cases):
        reword(c, i)
        base.append(c.b)
    mask = select_negated(base)
    items = [change(x, i) if i in mask else x for i, x in enumerate(base)]
    facts = [x.fact for x in items]
    separate(facts, dev, old)
    mix = {k: sum(f.kind == k for f in facts) for k in TOPICS}
    if mix != dict(zip(TOPICS, (20, 40, 40, 40, 60), strict=True)):
        raise ValueError("Bad grouping")
    verify_corpus(facts)
    blocked = {
        parse(q.question).stem.casefold()
        for name in (
            *previous,
            "p20bank/stress",
            "p17blind",
            "p17rewrite",
            "p18rewrite",
            "p18confirm/p18rewrite",
            "p19/p18rewrite",
            "../data/Test.csv",
        )
        for q in Dataset.load(root / name).questions
    }
    disjoint([parse(x.question).stem.casefold() for x in base], blocked, 200)
    disjoint([parse(x.question).stem.casefold() for x in items], blocked, 200)
    check_balance([len(x.options) for x in items], [x.answer for x in items if not x.options])
    with TemporaryDirectory(dir=root.parent) as tmp:
        path = Path(tmp) / "p20confirm"
        export(path, items)
        if rows(path) != items:
            raise ValueError("Invalid export")
        info = profile(Dataset.load(path).questions)
        info.update(
            families=len({f.family for f in facts}),
            new_families=len({f.family for f in facts if not prior[f.family]}),
            prior=len(old),
            seed=SEED,
            negated=len(mask),
            topics=mix,
        )
        (path / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        (path / "mask.json").write_text(json.dumps(sorted(mask)) + "\n")
        print(info)
        path.rename(root / "p20confirm")


if __name__ == "__main__":
    build(Path("../runs"))

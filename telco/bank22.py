import json
import re
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from telco.audit15 import rows
from telco.bank12 import separate
from telco.diagnose import DATABASE, Dataset
from telco.documents import Documents
from telco.language14 import intent, parse, profile
from telco.language17 import suffix
from telco.source22 import BANKS, ROOT, extract, prior, tables
from telco.synthesis import Fact, Item, export

SEED = 220194


def tasks(size: int, rng: Random) -> list[tuple[int, str]]:
    cases = [(0, k) for k in ("TRUE", "FALSE") for _ in range(25 * size)]
    for n, count in ((3, 10), (4, 25), (5, 15)):
        cases.extend((n, "ABCDE"[i % n]) for i in range(count * size))
    rng.shuffle(cases)
    return cases


def wording(f: Fact, v: str, i: int) -> str:
    s = f.stem
    if f.kind == "number":
        if v:
            return ("", "Under the specified conditions, ", "The specification states that ")[
                i % 3
            ] + s.replace("@", v)
        prefix = (
            "Which value applies here?",
            "What quantity completes this statement?",
            "What is the specified value?",
        )
        return prefix[i % 3] + " " + s.replace("@", "…")
    if f.kind == "pair":
        a, b, c = re.findall('"([^"]+)"', s)
        if v:
            return (
                f"The table lists {v} for {a} and {b} respectively under {c}.",
                f"For {a} and {b}, the values in column {c} are {v}, in that order.",
            )[i % 2]
        return (
            f"Which pair of values does the table report for {a} and {b} under {c}, in order?",
            f"In column {c}, what are the entries for {a} and {b} respectively?",
            f"What values correspond to rows “{a}” and “{b}” in column “{c}”, in that order?",
        )[i % 3]
    if f.kind == "gloss":
        if v:
            return (
                f"{v} means {s}.",
                f"{v} is the name given to {s}.",
                f"The expression “{v}” denotes {s}.",
            )[i % 3]
        return (
            f"Which term means {s}?",
            f"What is the name for {s}?",
            f"Which term corresponds to this definition? {s}.",
        )[i % 3]
    first, _, action = s.partition("he @ ")
    lead = first[:-1]
    core = re.sub(r"^(shall|must) ", "", action)
    if f.kind == "sequence":
        lead = "In this procedure step, " + lead[:1].lower() + lead[1:]
    if f.kind == "condition":
        action = "has to " + core
    if v:
        if f.kind == "rule" and i % 3 == 2 and not core.startswith("not "):
            return f"The {v} has an obligation to {core}"
        if f.kind == "rule" and i % 3 == 1 and not core.startswith("not "):
            return f"The entity responsible for this action is the {v}. Action: {core}"
        return f"{lead}the {v} {action}" if lead else f"The {v} {action}"
    if f.kind == "rule" and i % 3 == 1 and not core.startswith("not "):
        return f"Which entity is responsible for this action? {core}"
    subject = ("which party", "which node", "which participant")[i % 3]
    return (lead + subject + " " + action).rstrip(".") + "?"


def build_item(
    f: Fact, n: int, key: str, alternatives: tuple[str, ...], i: int, rng: Random
) -> Item:
    if f.kind == "number":
        raw, unit = f.value.split()
        value = int(raw)
        numbers = sorted(
            {value * 2, value * 3, value + 1, max(1, value // 2), value + 5, value + 10} - {value}
        )
        wrong = [f"{v} {unit}" for v in rng.sample(numbers, max(n - 1, 1))]
    elif f.kind == "pair":
        a, b = f.value.split(" / ")
        wrong = [b + " / " + a, a + " / " + a, b + " / " + b]
        if n == 5:
            wrong.append(next(x for x in alternatives if x not in [f.value, *wrong]))
    else:
        wrong = rng.sample(
            [x for x in alternatives if x.casefold() not in f.evidence.casefold()], max(n - 1, 1)
        )
    choices = {}
    if n:
        values = wrong[: n - 1]
        rng.shuffle(values)
        values.insert("ABCDE".index(key), f.value)
        choices = dict(zip("ABCDE"[:n], values, strict=True))
    token = "" if n else f.value if key == "TRUE" else wrong[0]
    return Item(f, wording(f, token, i) + suffix(f), choices, key)


def validate(item: Item) -> None:
    f = item.fact
    if item.options:
        values = {x.casefold() for x in item.options.values()}
        if len(values) != len(item.options) or item.options[item.answer] != f.value:
            raise ValueError("Wrong choice")
    else:
        exact = any(item.question == wording(f, f.value, i) + suffix(f) for i in range(3))
        if item.answer != ("TRUE" if exact else "FALSE"):
            raise ValueError("Wrong assertion")


def bucket(q: str, opts: dict[str, str]) -> tuple[str, bool]:
    return intent(parse(q).stem, opts), bool(opts)


def select(pool: list[Fact], size: int, rng: Random, blocked: set[str]) -> list[Item]:
    pending = tasks(size, rng)
    source = Dataset.load(ROOT / "../data/Test.csv")
    goals = Counter(bucket(q.question, q.options) for q in source.questions * size)
    choices = {k: tuple(sorted({f.value for f in pool if f.kind == k})) for k in ("gloss", "pair")}
    actors = tuple(sorted({f.value for f in pool if f.kind in ("rule", "sequence", "condition")}))
    used: set[str] = set()
    counts: Counter[str] = Counter()
    items: list[Item] = []
    rng.shuffle(pool)
    pool.sort(key=lambda f: f.kind not in ("sequence", "condition", "number", "pair"))
    for limit in (2, 4, 8, 16):
        for f in pool:
            if not pending:
                return items
            if (
                f.doc in used
                or f.key in used
                or f.evidence.casefold() in used
                or counts[f.family] >= limit
                or len(f.stem.split()) > 32
            ):
                continue
            if f.kind == "pair" and not any(k == "table" and goals[k, m] for k, m in goals):
                continue
            for mc in rng.sample([True, False], 2):
                slot = next(((n, k) for n, k in pending if bool(n) == mc), None)
                if slot is None:
                    continue
                n, key = slot
                i = rng.randrange(3)
                sample = rng.sample(
                    choices.get(f.kind, actors), min(24, len(choices.get(f.kind, actors)))
                )
                item = build_item(f, n, key, tuple(sample), i, rng)
                b = bucket(item.question, item.options)
                stem = parse(item.question).stem.casefold()
                if goals[b] <= 0 or stem in blocked or "@" in stem:
                    continue
                if f.kind == "pair" and b[0] != "table":
                    continue
                validate(item)
                counts[f.family] += 1
                used.update((f.doc, f.key, f.evidence.casefold()))
                blocked.add(stem)
                pending.remove(slot)
                goals[b] -= 1
                items.append(item)
                break
    if pending:
        raise ValueError(f"Unmatched strata {+goals}")
    return items


def verify(items: list[Item]) -> None:
    passages = Documents(DATABASE).read([x.fact.doc for x in items])
    for item, text in zip(items, passages, strict=True):
        f = item.fact
        if not text or f.evidence not in text:
            raise ValueError("Missing evidence")
        source = tables(text) if f.kind == "pair" else extract(text)
        if {x.value for x in source if x.stem == f.stem} != {f.value}:
            raise ValueError("Ambiguous source")
        validate(item)


def build() -> None:
    rng = Random(SEED)
    dev, old = prior()
    pool = [Fact(**json.loads(x)) for x in (ROOT / "p22pool.jsonl").read_text().splitlines()]
    names = (*BANKS, "p21bank/rewrite", "p20bank/stress", "../data/Test.csv")
    blocked = {
        parse(q.question).stem.casefold()
        for name in names
        for q in Dataset.load(ROOT / name).questions
    }
    families = sorted({f.family for f in pool})
    train = set(rng.sample(families, len(families) // 3))
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        folder = Path(tmp) / "p22bank"
        folder.mkdir()
        for size, key in enumerate(("dev", "blind"), 1):
            keys = {x.key for x in old}
            seen = {x.evidence.casefold() for x in old}
            sample = [
                f
                for f in pool
                if (f.family in train) == (size == 1)
                and f.key not in keys
                and f.evidence.casefold() not in seen
            ]
            items = select(sample, size, rng, blocked)
            rng.shuffle(items)
            separate([x.fact for x in items], dev, old)
            verify(items)
            old.update(x.fact for x in items)
            path = folder / key
            export(path, items)
            if rows(path) != items:
                raise ValueError("Export drift")
            info = profile(Dataset.load(path).questions)
            info.update(
                families=len({x.fact.family for x in items}),
                seed=SEED,
                kinds=Counter(x.fact.kind for x in items),
            )
            print(key, info, flush=True)
            (path / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        folder.rename(ROOT / "p22bank")


if __name__ == "__main__":
    build()

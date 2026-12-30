from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from telco.audit15 import rows
from telco.bank22 import build_item, validate, verify
from telco.diagnose import Dataset
from telco.reconcile import Snapshot
from telco.synthesis import Fact, Item, export
from telco.trial21 import ROOT, Search
from telco.trial23 import development
from telco.verify19 import hits

KEYS = ("positive", "negative")
FOLDER = ROOT / "p29contrast"


def create(f: Fact, alternatives: tuple[str, ...], i: int, rng: Random) -> tuple[Item, Item]:
    a = build_item(f, 0, "TRUE", alternatives, i, rng)
    b = build_item(f, 0, "FALSE", alternatives, i, rng)
    paired([a], [b])
    return a, b


def paired(a: list[Item], b: list[Item]) -> None:
    if not a:
        raise ValueError("Empty contrast")
    for x, y in zip(a, b, strict=True):
        if (
            x.fact != y.fact
            or x.question == y.question
            or x.options
            or y.options
            or (x.answer, y.answer) != ("TRUE", "FALSE")
        ):
            raise ValueError("Unmatched contrast")
        validate(x)
        validate(y)


def aligned(a: Snapshot, b: Snapshot) -> None:
    if not a.ids or a.ids != b.ids or a.texts != b.texts or len(a.ids) != len(a.texts):
        raise ValueError("Evidence changed")


def build() -> None:
    facts = [item.fact for item in rows(ROOT / "p22bank/dev")]
    rng = Random(290317)
    actors = tuple(sorted({x.value for x in facts if x.kind in ("rule", "sequence", "condition")}))
    terms = tuple(sorted({x.value for x in facts if x.kind == "gloss"}))
    first = []
    second = []
    for f in facts:
        a, b = create(f, terms if f.kind == "gloss" else actors, rng.randrange(3), rng)
        first.append(a)
        second.append(b)
    paired(first, second)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        folder = Path(tmp) / FOLDER.name
        folder.mkdir()
        for key, items in zip(KEYS, (first, second), strict=True):
            verify(items)
            export(folder / key, items)
            if rows(folder / key) != items or len({x.question for x in items}) != 100:
                raise ValueError("Invalid contrast")
        folder.rename(FOLDER)


def source(key: str) -> Dataset:
    if key in KEYS:
        return Dataset.load(FOLDER / key)
    if key not in ("dev", "practice"):
        raise ValueError("Unknown panel")
    return development(key)


def baseline(key: str) -> list[Snapshot]:
    name = "dev" if key in KEYS else key
    return Snapshot.load(ROOT / ("p28s" + name + "structured"))


def frozen(key: str) -> Search:
    data = source(key)
    original = development("dev" if key in KEYS else key)
    pool = baseline(key)
    if key in KEYS and [x.fact for x in rows(FOLDER / key)] != [
        x.fact for x in rows(ROOT / "p22bank/dev")
    ]:
        raise ValueError("Source order drift")
    cache = {}
    for q, r, s in zip(data.questions, original.questions, pool, strict=True):
        if s.key != r.id or q.question in cache:
            raise ValueError("Invalid replay")
        cache[q.question] = hits(s)
    return cache.__getitem__


if __name__ == "__main__":
    build()
    for key in (*KEYS, "dev", "practice"):
        frozen(key)
        print(key, len(source(key).questions))
